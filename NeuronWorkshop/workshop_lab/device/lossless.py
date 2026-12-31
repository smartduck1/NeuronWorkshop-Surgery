"""Compact inline ONNX constants using measured symmetry, repetition or sparsity.

Any exceptions, including negative zeros, retain their actual FP32 bits. Verify
the reconstruction alone under ONNX Runtime, independently of the model's input
types. Test native runtime behavior separately before promotion.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import helper as oh,numpy_helper as nh
from workshop_core.common import require,sha,name_ok
from .front import session


def _candidates(a,selection):
    if selection in ("auto","sparse"):
        yield "sparse",None,None,None,np.zeros_like(a)
    if a.shape[0]<2:return
    n=len(a)
    if selection in ("auto","repeat"):
        seed=a[:1]
        yield "repeat",seed,None,None,np.broadcast_to(seed,a.shape)
        # Sample several rows to avoid amplifying a single unusual first row.
        # Choose independently per column and compare raw bits, including -0.
        p=np.linspace(0,n-1,min(n,17),dtype=int)
        seed=a[:1].copy()
        counts=np.zeros(seed.shape[1:],dtype=np.int32)
        bits=seed.view("u4")[0:1]
        counts=counts.reshape(bits.shape)
        for i in p:
            x=a[i:i+1].view("u4")
            np.copyto(bits,x,where=counts==0)
            counts+=np.where(bits==x,1,-1).astype(np.int32)
        yield "repeat",seed,None,None,np.broadcast_to(seed,a.shape)
    for mode in ("mirror","negate","cosine","sine"):
        if selection not in ("auto",mode):continue
        length=(n+1)//2
        sign=np.ones(a.shape[-1]if a.ndim>1 else 1,dtype="f")
        if mode in ("cosine","sine"):sign[1::2]*=-1
        if mode in ("sine","negate"):sign*=-1
        seed=a[:length]
        idx=np.arange(n-length-1,-1,-1,dtype="int64")
        yield mode,seed,idx,sign,np.concatenate([seed,seed[idx]*sign],axis=0)


def pack(raw,*,targets=None,require_smaller=False):
    """Produce a standalone graph and a read-back audit of each requested constant.

    Pass targets={"tensor":"auto"} or a list of names. Explicit modes are
    repeat, sparse, mirror, negate, sine and cosine. With no selection this
    reproduces the earlier three-filter preset at the actual bank dimensions.
    """
    doc=onnx.load_model_from_string(raw)
    g=doc.graph
    from workshop_core.onnx_io import _all_tensors
    require(all(not t.external_data and t.data_location!=onnx.TensorProto.EXTERNAL for t in _all_tensors(doc)),"Inline graph weights first")
    require(onnx.helper.find_min_ir_version_for(doc.opset_import,ignore_unknown=True)<=doc.ir_version,
            "Unsupported ONNX opset and IR combination")
    onnx.checker.check_model(doc)
    version=next((v.version for v in doc.opset_import if v.domain==""),0)
    require(version>=11,"Use ONNX opset 11 or newer")
    if targets is None:targets={"cosk":"cosine","sink":"sine","mel":"sparse"}
    elif type(targets)in (tuple,list):
        require(len(set(targets))==len(targets),"Duplicate selected name")
        targets={x:"auto"for x in targets}
    weights={w.name:w for w in g.initializer}
    require(type(targets)is dict and targets and set(targets)<=set(weights),"Select existing initializers")
    require(not any(k.name in targets for k in g.input),"Cannot compact overridable graph inputs")
    existing=set(weights)|{t.name for t in (*g.input,*g.output,*g.value_info)}
    existing.update(n for node in g.node for n in [*node.input,*node.output]if n)
    old={k:nh.to_array(weights[k]).copy(order="C")for k in targets}
    tensor_list=[]
    nodes=[]
    audit={}
    def tensor(name,value):
        tensor_list.append(nh.from_array(np.ascontiguousarray(value),name))
        return name
    def op(kind,inputs,out,**settings):
        nodes.append(oh.make_node(kind,inputs,[out],**settings))
        return out
    for i,(key,a)in enumerate(old.items()):
        name_ok(key)
        require(a.dtype==np.dtype("<f4")and a.ndim>=1 and 0<a.size<2**31 and np.isfinite(a).all(),
                "Select nonempty finite FP32 arrays")
        root=f"__workshop_{i}_"
        require(not any(k.startswith(root)for k in existing),"Rename conflicting graph constants")
        best=None
        for mode,seed,idx,sign,expect in _candidates(a,targets[key]):
            mask=np.flatnonzero(a.view("<u4").reshape(-1)!=expect.view("<u4").reshape(-1)).astype("<i4")
            cost=sum(v.nbytes for v in (seed,idx,sign)if v is not None)+8*len(mask)
            if best is None or cost<best[0]:best=cost,mode,seed,idx,sign,mask
        require(best is not None,"Invalid packing mode or insufficient rows")
        cost,mode,seed,idx,sign,mask=best
        if seed is None:
            base=op("ConstantOfShape",[tensor(root+"shape",np.array([a.size],np.int64))],root+"zeros")
        elif mode=="repeat":
            tiled=op("Expand",[tensor(root+"seed",seed),tensor(root+"shape",np.asarray(a.shape,np.int64))],root+"repeat")
            base=op("Reshape",[tiled,tensor(root+"flat",np.array([-1],np.int64))],root+"fold")
        else:
            start=tensor(root+"seed",seed)
            rest=op("Gather",[start,tensor(root+"index",idx)],root+"mirror",axis=0)
            if sign is not None:rest=op("Mul",[rest,tensor(root+"sign",sign)],root+"flip")
            joined=op("Concat",[start,rest],root+"cat",axis=0)
            base=op("Reshape",[joined,tensor(root+"flat",np.array([-1],np.int64))],root+"fold")
        if len(mask):
            base=op("ScatterElements",[base,tensor(root+"changes",mask),
                    tensor(root+"data",a.ravel()[mask])],root+"restored",axis=0)
        op("Reshape",[base,tensor(root+"dims",np.array(a.shape,dtype=np.int64))],key)
        audit[key]=dict(elements=a.size,exceptions=len(mask),mode=mode,sha256=sha(a.tobytes()),
                        uncompressed=a.nbytes,arrays=cost)
    # Verify exactly the emitted reconstruction subgraph. It has no application inputs.
    outputs=[oh.make_tensor_value_info(k,onnx.TensorProto.FLOAT,a.shape)for k,a in old.items()]
    test=oh.make_model(oh.make_graph(nodes,"workshop.readback",[],outputs,initializer=tensor_list),
                    opset_imports=[oh.make_opsetid("",version)],ir_version=doc.ir_version)
    verifier=session(test.SerializeToString(),1)
    values=verifier.run(list(old),{})
    for k,out in zip(old,values,strict=True):
        require(out.shape==old[k].shape and out.dtype==old[k].dtype and out.tobytes()==old[k].tobytes(),
                "Constant failed exact readback "+k)
    for k in old:g.initializer.remove(weights[k])
    g.initializer.extend(tensor_list)
    for i,n in enumerate(nodes):g.node.insert(i,n)
    onnx.checker.check_model(doc,full_check=True)
    result=doc.SerializeToString()
    require(not require_smaller or len(result)<len(raw),"Graph would not shrink")
    return result,audit


def stage_compact(project,plan,*,parent="base",scratch=None):
    """Compare candidate transformations and keep the smallest one passing every supplied check.

    A trim or convolution fusion requires explicit test inputs. Sparse constant
    storage verifies every stored bit independently. Final acceptance still
    requires separate held-out evidence or an explicit ungraded bake.
    """
    from pathlib import Path
    import tempfile
    from workshop_core.archive import ArchiveProject
    from workshop_core.common import keys,digest,number,load,write_new
    from workshop_core.partition import training_keys
    from workshop_core.resident import checkout
    from workshop_core.runners import OnnxRuntime
    from .front import compare,trim
    require(isinstance(project,ArchiveProject),"Use a structural history")
    if isinstance(plan,(str,Path)):plan=load(plan)
    keys(plan,["candidates"],["examples","tolerance","label","require_smaller"],label="compaction")
    options=plan["candidates"]
    examples=plan.get("examples",[])
    tol=number(plan.get("tolerance",0))
    shrink=plan.get("require_smaller",True)
    require(type(shrink)is bool and tol>=0 and type(options)is list and options and type(examples)is list,
            "Choose a list of candidates and numeric comparison tolerance")
    tagged={}
    for row in examples:
        keys(row,["id","input"])
        require(name_ok(row["id"])not in tagged,"Duplicate check ID")
        tagged[row["id"]]=row["input"]
    exclude=training_keys(tagged.values())
    require(len(exclude)==len(tagged),"Duplicate check inputs")
    with checkout(project,parent,scratch=scratch)as path,tempfile.TemporaryDirectory(dir=scratch)as folder:
        require(path.is_file()and path.suffix.lower()==".onnx","Choose an inline ONNX model")
        raw=path.read_bytes()
        from workshop_core.onnx_io import _all_tensors
        require(all(not t.external_data and t.data_location!=onnx.TensorProto.EXTERNAL
                for t in _all_tensors(onnx.load_model_from_string(raw))),"Inline all graph weights")
        if tagged:
            meta=session(raw,1).get_inputs()
            feeds=[(k,OnnxRuntime._feed(meta,[dict(input=v)]))for k,v in tagged.items()]
        audit=[]
        best=None
        for i,option in enumerate(options):
            keys(option,[],["targets","trim"],label="candidate")
            require(option,"Choose targets or a trim")
            candidate=raw
            reads={}
            if "trim"in option:
                require(tagged,"Supply test inputs for structural filter changes")
                keys(option["trim"],["rim"],["bins","fuse","filters","projection"],label="filter plan")
            try:
                if "trim"in option:candidate=trim(raw,**option["trim"])
                if "targets"in option:
                    require(option["targets"]is not None,"Specify names or storage modes")
                    candidate,reads=pack(candidate,targets=option["targets"])
                check=compare(raw,candidate,feeds,tolerance=tol)if tagged else None
                eligible=(not shrink or len(candidate)<len(raw))and candidate!=raw and (check is None or check["matched"])
                audit.append(dict(index=i,bytes=len(candidate),readback=reads,checks=check,eligible=eligible))
                if eligible and (best is None or len(candidate)<len(best[1])):best=(i,candidate)
            except (ValueError,onnx.checker.ValidationError)as exc:
                audit.append(dict(index=i,eligible=False,reason=str(exc)))
        report=dict(before_bytes=len(raw),options=audit,plan=digest(plan),input=sha(raw),graded=False)
        if best is None:
            return dict(revision=None,reason="No changed graph passed all constraints",report=report)
        idx,final=best
        dest=Path(folder)/path.name
        write_new(dest,final)
        rev=project.stage(dest,parent=parent,label=plan.get("label","Graph compaction"),exclude=exclude or None)
        project.verify(rev)
        return dict(revision=rev,report=dict(report,selected=idx,after_bytes=len(final),output=sha(final)))


__all__=["pack","stage_compact"]
