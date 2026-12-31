"""Bake a live PyTorch network, including newly wired computation, into a standalone ONNX graph.

The operator supplies an in-memory network and several real tensor input batches.
No model code is loaded from a checkpoint. Check every returned tensor in ONNX
Runtime before publishing the graph. Parity evidence describes the tested
shapes and inputs only. It does not establish task quality on unseen inputs.
"""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
from .archive import ArchiveProject
from .common import (as_int,digest,hashfile,json_new,name_ok,number,optional,
                     publish_dir,require,sha)
from .onnx_io import _all_tensors


def _names(group):
    require(type(group)in (list,tuple) and group and all(name_ok(k) for k in group)
            and len(set(group))==len(group),"Choose distinct input and output names")
    return tuple(group)


def _data(mapping,names,torch):
    require(type(mapping)is dict and set(mapping)==set(names),"Every example must supply all named inputs")
    out=[]
    for k in names:
        v=mapping[k]
        t=v.detach().cpu().clone() if torch.is_tensor(v)else torch.from_numpy(np.array(v,copy=True))
        require(t.dtype in (torch.float16,torch.float32,torch.float64,torch.int32,torch.int64,torch.bool)
                and t.numel()>0 and bool(torch.isfinite(t).all()),"Use supported finite, nonempty CPU inputs")
        out.append(t)
    return tuple(out)


def _outputs(data,names,torch):
    if torch.is_tensor(data):data=(data,)
    require(type(data)in (tuple,list)and len(data)==len(names),"Return one tensor or a flat tuple of tensors")
    rows=[]
    for t in data:
        require(torch.is_tensor(t) and not t.is_complex() and t.numel() and bool(torch.isfinite(t).all()),
                "Each model return value must be a nonempty finite tensor")
        rows.append(t.detach().cpu().numpy().copy())
    return rows


def _fingerprint(data):
    return digest([dict(shape=list(x.shape),kind=str(x.dtype),values=sha(x.tobytes(order="C"))) for x in data])


def _axes(dynamic,names,samples,torch,modern):
    require(type(dynamic)is dict and set(dynamic)<=set(names),"Map dynamic axes by input name")
    labels={}
    profile={}
    for i,name in enumerate(names):
        spec=dynamic.get(name,{})
        require(type(spec)is dict,"Supply integer axis to symbolic name maps")
        dims=samples[0][i].ndim
        require(all(sample[i].ndim==dims and sample[i].dtype==samples[0][i].dtype for sample in samples),
                "Keep input ranks and types fixed")
        for axis,symbol in spec.items():
            as_int(axis,"dimension",0,dims-1)
            require(name_ok(symbol).isidentifier(),"Provide a valid dimension name")
            values=[int(s[i].shape[axis])for s in samples]
            require(len(set(values))>=2,"Test every variable axis at two sizes or more")
            require(profile.setdefault(symbol,values)==values,"Shared dimension names require matching sizes")
            if modern and symbol not in labels:
                require(values[0]>=2,"Trace with at least two elements on each dynamic axis")
                labels[symbol]=torch.export.Dim(symbol,min=1)
        for axis in range(dims):
            if axis not in spec:
                require(len({s[i].shape[axis]for s in samples})==1,"Declare each varying input dimension")
    if not dynamic:return {}
    if modern:
        return dict(dynamic_shapes=tuple({i:labels[k]for i,k in dynamic.get(name,{}).items()} for name in names))
    return dict(dynamic_axes=dynamic)


def _check_graph(path,names,outputs):
    onnx=optional("onnx","onnx")
    m=onnx.load(path,load_external_data=False)
    require(not m.training_info and all(not t.external_data and t.data_location!=onnx.TensorProto.EXTERNAL
            for t in _all_tensors(m)),"The graph requires an external training or weight file")
    require([i.name for i in m.graph.input]==list(names),"Exporter dropped, renamed or reordered an input")
    require([i.name for i in m.graph.output]==list(outputs),"Exporter changed the output contract")
    require(all(node.domain in ("","ai.onnx")for node in m.graph.node),
            "Custom runtime operators cannot be verified in the standalone exporter")
    require(len(list(path.parent.iterdir()))==1,"Exporter wrote additional files. Use the archive path instead.")
    onnx.checker.check_model(m,full_check=True)
    return dict(operators=len(m.graph.node),constants=len(m.graph.initializer),
                bytes=path.stat().st_size,sha256=hashfile(path))


def _compare(ref,got,atol,rtol):
    require(ref.shape==got.shape and ref.dtype==got.dtype and np.isfinite(got).all(),"ONNX signature or value drift")
    if ref.dtype.kind in "iub":
        require(np.array_equal(got,ref),"Integer ONNX output mismatch")
        return 0.
    change=np.abs(got.astype(float)-ref.astype(float))
    require(np.isfinite(change).all() and np.all(change<=atol+rtol*np.abs(ref.astype(float))),
            f"ONNX output drift, worst absolute difference {float(change.max()):.8g}")
    return float(change.max())


def _export(net,folder,examples,names,outputs,dynamic,atol,rtol,opset,backend):
    torch=optional("torch","export")
    ort=optional("onnxruntime","onnx")
    require(isinstance(net,torch.nn.Module),"Supply a trusted, constructed PyTorch module")
    require(backend in ("dynamo","torchscript"),"Select dynamo or torchscript explicitly")
    require(min(number(atol),number(rtol))>=0,"Declare nonnegative parity tolerances")
    as_int(opset,"opset",18)
    names,outputs=_names(names),_names(outputs)
    require(not set(names).intersection(outputs),"Use separate input and output names")
    samples=[_data(row,names,torch)for row in examples]
    tags=[_fingerprint([t.numpy()for t in row])for row in samples]
    require(len(tags)>=2 and len(tags)==len(set(tags)),"Use at least two distinct confirmation examples")
    modern=backend=="dynamo"
    if modern:optional("onnxscript","export")
    axes=_axes(dynamic or {},names,samples,torch,modern)
    net=copy.deepcopy(net).cpu().eval()
    snapshots=[]
    for row in samples:
        with torch.no_grad():
            result=_outputs(net(*(t.clone()for t in row)),outputs,torch)
            again=_outputs(net(*(t.clone()for t in row)),outputs,torch)
        require(_fingerprint(result)==_fingerprint(again),"The model is unstable. Pass mutable memory as explicit inputs.")
        snapshots.append(result)
    path=Path(folder)/"network.onnx"
    with torch.no_grad():
        torch.onnx.export(net,tuple(t.clone()for t in samples[0]),str(path),input_names=list(names),
                          output_names=list(outputs),opset_version=opset,external_data=False,
                          dynamo=modern,verbose=False,**axes)
    info=_check_graph(path,names,outputs)
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])
    tested=[]
    for i,(row,expected)in enumerate(zip(samples,snapshots,strict=True)):
        feed={key:t.numpy()for key,t in zip(names,row,strict=True)}
        errors=[]
        for _ in range(2):
            observed=session.run(list(outputs),feed)
            errors.append([_compare(a,b,atol,rtol)for a,b in zip(expected,observed,strict=True)])
        tested.append(dict(inputs=tags[i],shapes=[list(t.shape)for t in row],
                           reference=_fingerprint(expected),errors=errors))
    require(hashfile(path)==info["sha256"],"Graph changed during confirmation")
    return dict(type="workshop.frozen.v1",**info,backend=backend,opset=opset,inputs=list(names),
                outputs=list(outputs),tested=tested,atol=atol,rtol=rtol,
                worst=max(max(max(r)for r in q["errors"])for q in tested),graded=False)


def freeze(model,output,examples,*,inputs,outputs,dynamic=None,atol=1.e-5,rtol=1.e-5,opset=18,backend="dynamo"):
    """Write network.onnx and a reload report to a fresh directory.

    Inputs are ordered by inputs and passed as positional tensors. Examples is
    a list of dictionaries. Supply dynamic={"x": {0: "batch"}} to permit
    variable batch size. Include at least two sizes for every variable axis.
    """
    with publish_dir(output)as root:
        report=_export(model,root,examples,inputs,outputs,dynamic,atol,rtol,opset,backend)
        json_new(root/"parity.json",report)
    return report


def freeze_pair(original,candidate,output,examples,**options):
    """Capture both networks and start a reversible structural history from their physical graphs."""
    rows=list(examples)
    with publish_dir(output)as root,tempfile.TemporaryDirectory(prefix="workshop-candidate-")as tmp:
        first=freeze(original,root/"original",rows,**options)
        second=freeze(candidate,Path(tmp)/"edited",rows,**options)
        model=root/"original"/"network.onnx"
        project=ArchiveProject(model,root/"history")
        rev=project.stage(Path(tmp)/"edited"/"network.onnx",label="Freeze wired computation")
        project.verify(rev)
        data=dict(type="workshop.frozen-pair.v1",revision=rev,base=project.base_id,
                  original=first,candidate=second,graded=False)
        json_new(root/"wiring.json",data)
    return data
