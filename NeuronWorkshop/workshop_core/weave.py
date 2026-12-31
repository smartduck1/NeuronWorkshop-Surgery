"""Turn compatible donor stacks into one network with editable cross-connections.

Each depth has a single larger weight tensor. The original coefficients
occupy independent blocks. New off-diagonal entries carry features between
streams without a side model, runtime router or hook. Build the isolated
baseline once. Stage connections with a normal Project and bake later.

This tool composes explicitly declared feed-forward fragments. It does not
infer tokenizers, convolution layouts, normalizers, feature semantics or
the rest of an unknown architecture. Compare the isolated baseline to each
source fragment on the same inputs before attributing any effects.
"""
from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
import re
import math

import numpy as np
from .common import (as_int,digest,inside,json_new,keys,load,name_ok,number,
                     optional,publish_dir,require,sync_file,write_new)
from .edits import numeric,Inputs
from .formats import open_model
from .partition import checked,training_keys


def _ranges(widths):
    at=0
    result={}
    for tag,width in widths.items():
        size=as_int(width,"layer width",1)
        result[tag]=[at,at+size]
        at+=size
    return result


def _geometry(spec,nd):
    keys(spec,[],["activation","strides","pads","dilations","reduce"])
    act=spec.get("activation","linear")
    require(act in ("linear","relu","tanh","silu"),"Unknown activation")
    reduce=spec.get("reduce")
    require(reduce in (None,"mean")and (nd or reduce is None),"Use mean reduction only after convolution")
    options={}
    for k in ("pads","strides","dilations"):
        if k not in spec:continue
        require(nd and type(spec[k])is list and len(spec[k])==nd*(2 if k=="pads"else 1),
                "Convolution geometry does not match the spatial axes")
        options[k]=[as_int(v,k,0 if k=="pads"else 1,2**31-1)for v in spec[k]]
    return act,reduce,options


def _prepare(plan,root,trusted):
    keys(plan,["streams","layers"],["format","precision","allow_rounding","external"],label="network")
    mode=plan.get("format","onnx")
    require(mode in ("onnx","npz"),"Choose ONNX or a dense NPZ")
    precision=plan.get("precision","F32")
    require(precision in ("F32","F64"),"Choose F32 or F64")
    external=plan.get("external",False)
    rounding=plan.get("allow_rounding",False)
    require(type(rounding)is bool and type(external)is bool and (mode=="onnx"or not external),
            "Choose boolean conversion settings")
    definitions=plan["layers"]
    require(type(definitions)is list and definitions,"List the computations at each depth")
    streams=plan["streams"]
    require(type(streams)is list and 2<=len(streams)<=64,"Select 2 to 64 input streams")
    sources={}
    for spec in streams:
        keys(spec,["name","model","layers"],["id"])
        tag=name_ok(spec["name"])
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}",tag)and tag.casefold() not in
                {k.casefold() for k in sources},"Choose distinct stream names using letters, digits and underscores")
        path=inside(root,spec["model"],file=False)
        model=open_model(path,trusted=trusted)
        sid=digest(model.snapshot())
        require(sid==spec.get("id",sid),"Source checkpoint identity changed")
        matrices=spec["layers"]
        require(type(matrices)is list and len(matrices)==len(definitions),"Choose one projection per depth")
        for layer in matrices:
            keys(layer,["weight"],["bias","transpose"])
            require(type(layer.get("transpose",False))is bool,"Choose an orientation")
        sources[tag]=(model,matrices,sid)
    steps=[]
    total=0
    for i,spec in enumerate(definitions):
        inputs={}
        outputs={}
        kernel=None
        for tag,(model,rows,_)in sources.items():
            layer=rows[i]
            shape=model.slot(name_ok(layer["weight"])).shape
            require(2<=len(shape)<=5 and (len(shape)==2 or mode=="onnx"and not layer.get("transpose")),
                    "Choose a matrix or a channel-first convolution kernel")
            if layer.get("transpose"):shape=shape[::-1]
            if kernel is None:kernel=shape[2:]
            require(kernel==shape[2:],"Use equal convolution geometry at each depth")
            if "bias"in layer:
                require(model.slot(name_ok(layer["bias"])).shape==(shape[0],),"Check bias width")
            inputs[tag],outputs[tag]=int(shape[1]),int(shape[0])
        nd=len(kernel)
        act,red,geometry=_geometry(spec,nd)
        inbound,outbound=_ranges(inputs),_ranges(outputs)
        if i:
            last=steps[-1]
            require(inbound==last["outputs"]and nd==(0 if last["reduce"]else len(last["shape"])-2),
                    "Neighboring stages disagree on width or spatial rank")
        shape=[sum(outputs.values()),sum(inputs.values()),*kernel]
        total+=math.prod(shape)+shape[0]
        steps.append(dict(weight=f"stage.{i}.weight",bias=f"stage.{i}.bias",shape=shape,
                          activation=act,reduce=red,geometry=geometry,inputs=inbound,outputs=outbound))
    if mode=="onnx"and not external:
        require(total*(4 if precision=="F32"else 8)<(1500<<20),"Use external=true for large ONNX weights")
    return sources,dict(type="workshop.weave.v1",format=mode,precision=precision,external=external,
                        streams=list(sources),stages=steps,
                        provenance={k:dict(model=sid,layers=rows)for k,(_,rows,sid)in sources.items()})


class _Writer:
    def __init__(self,tmp,layout,stack):
        self.layout=layout
        self.tmp=tmp
        self.npz=layout["format"]=="npz"
        self.arrays={}
        self.fp=None
        if self.npz:return
        self.lib=optional("onnx","onnx")
        self.items=[]
        self.kind=self.lib.TensorProto.FLOAT if layout["precision"]=="F32"else self.lib.TensorProto.DOUBLE
        if layout["external"]:self.fp=stack.enter_context((tmp/"coefficients.bin").open("xb"))

    def add(self,name,array):
        if self.npz:
            self.arrays[name]=array
        elif self.fp is None:self.items.append(self.lib.numpy_helper.from_array(array,name))
        else:
            obj=self.lib.TensorProto()
            obj.name=name
            obj.data_type=self.kind
            obj.data_location=self.lib.TensorProto.EXTERNAL
            obj.dims.extend(array.shape)
            pos=self.fp.tell()
            for key,value in dict(location="coefficients.bin",offset=str(pos),length=str(array.nbytes)).items():
                pair=obj.external_data.add()
                pair.key,pair.value=key,value
            self.fp.write(memoryview(array).cast("B"))
            self.items.append(obj)

    def finish(self):
        layout=self.layout
        steps=layout["stages"]
        if self.npz:
            with (self.tmp/"combined.npz").open("xb")as f:
                np.savez(f,**self.arrays)
                sync_file(f)
            return dict(type="dense",layers=[{k:s[k]for k in ("weight","bias","activation")}for s in steps],
                        task="values",trace=True)
        if self.fp is not None:sync_file(self.fp)
        lib=self.lib
        h=lib.helper
        names=layout["streams"]
        inputs,outputs,nodes=[],[],[]
        def info(key,pair,spatial):
            return h.make_tensor_value_info(key,self.kind,["batch",pair[1]-pair[0],*spatial])
        dims=["axis"+str(i)for i in range(len(steps[0]["shape"])-2)]
        for tag in names:
            inputs.append(info("input."+tag,steps[0]["inputs"][tag],dims))
        current="joined"
        nodes.append(h.make_node("Concat",[x.name for x in inputs],[current],axis=1))
        for i,s in enumerate(steps):
            key=f"stage.{i}"
            args=[current,s["weight"],s["bias"]]
            current=key+".pre"
            if len(s["shape"])>2:
                nodes.append(h.make_node("Conv",args,[current],**s["geometry"]))
                dims=[key+".axis"+str(k)for k in range(len(dims))]
            else:nodes.append(h.make_node("Gemm",args,[current],transB=1))
            act=s["activation"]
            if act!="linear":
                out=key+".post"
                if act=="silu":
                    nodes.append(h.make_node("Sigmoid",[current],[key+".gate"]))
                    nodes.append(h.make_node("Mul",[current,key+".gate"],[out]))
                else:nodes.append(h.make_node({"relu":"Relu","tanh":"Tanh"}[act],[current],[out]))
                current=out
            if s["reduce"]:
                nodes.append(h.make_node("GlobalAveragePool",[current],[key+".mean"]))
                nodes.append(h.make_node("Flatten",[key+".mean"],[key+".reduced"],axis=1))
                current=key+".reduced"
                dims=[]
        widths=[]
        for tag in names:
            pair=steps[-1]["outputs"][tag]
            outputs.append(info("output."+tag,pair,dims))
            widths.append(pair[1]-pair[0])
        self.items.append(lib.numpy_helper.from_array(np.asarray(widths,dtype="<i8"),"widths"))
        nodes.append(h.make_node("Split",[current,"widths"],[x.name for x in outputs],axis=1))
        graph=h.make_graph(nodes,"Neuron Workshop",inputs,outputs,initializer=self.items)
        model=h.make_model(graph,producer_name="Neuron Workshop",opset_imports=[h.make_opsetid("",18)])
        model.ir_version=9
        path=self.tmp/"combined.onnx"
        write_new(path,model.SerializeToString())
        lib.checker.check_model(str(path))
        return dict(type="onnx",output=outputs[0].name,task="values",layers=[f"stage.{i}.pre"for i in range(len(steps))])


def build(plan,output,*,source_dir=None,trusted=False):
    """Create an isolated multi-stream baseline. All original coefficients are copied explicitly."""
    if isinstance(plan,(str,Path)):
        p=Path(plan).resolve(strict=True)
        if source_dir is None:source_dir=p.parent
        plan=load(p)
    sources,layout=_prepare(plan,Path(source_dir or Path.cwd()),trusted)
    dtype="<f4" if layout["precision"]=="F32"else "<f8"
    max_error=0.
    with publish_dir(output)as tmp:
        with ExitStack()as stack:
            writer=_Writer(tmp,layout,stack)
            for i,s in enumerate(layout["stages"]):
                w=np.zeros(s["shape"],dtype)
                b=np.zeros(w.shape[0],dtype)
                for tag,(model,layers,_)in sources.items():
                    spec=layers[i]
                    rows=slice(*s["outputs"][tag])
                    cols=slice(*s["inputs"][tag])
                    for role,region in (("weight",w[rows,cols]),("bias",b[rows])):
                        if role not in spec:continue
                        value=numeric(model.read(spec[role]))
                        if role=="weight"and spec.get("transpose",False):value=value.T
                        require(value.shape==region.shape,"Shape drift while combining")
                        region[:]=value
                        require(np.isfinite(region).all(),"Combined precision overflow")
                        if not np.array_equal(region,value):
                            require(plan.get("allow_rounding")is True,
                                    "Use F64 or explicitly allow rounding in the baseline")
                            max_error=max(max_error,float(np.abs(region.astype(float)-value).max()))
                writer.add(s["weight"],w)
                writer.add(s["bias"],b)
                del w,b
            runtime=writer.finish()
        for model,_,sid in sources.values():
            require(digest(model.snapshot())==sid,"A source model changed during composition")
        entry="combined."+layout["format"]
        combined=open_model(tmp/entry)
        layout.update(base=digest(combined.snapshot()),entry=entry,max_rounding=max_error)
        layout["id"]=digest(layout)
        json_new(tmp/"layout.json",layout)
        json_new(tmp/"runtime.json",runtime)
        return dict(model=entry,base=layout["base"],id=layout["id"],streams=layout["streams"],
                    stages=len(layout["stages"]),max_rounding=max_error)


def _layout(project,layout):
    if isinstance(layout,(str,Path)):layout=load(layout)
    require(layout["type"]=="workshop.weave.v1"and layout["id"]==digest({k:v for k,v in layout.items()if k!="id"})
            and layout["base"]==project.base_id,"Layout does not match this model")
    for i,s in enumerate(layout["stages"]):
        require(s["weight"]==f"stage.{i}.weight"and list(project.model.slot(s["weight"]).shape)==s["shape"],
                "Mismatched stage identity")
        for k,n in [("inputs",s["shape"][1]),("outputs",s["shape"][0])]:
            at=0
            for tag in layout["streams"]:
                a,b=s[k][tag]
                require(as_int(a)==at and as_int(b)>a,"Noncontiguous channel range")
                at=b
            require(at==n and set(layout["streams"])==set(s[k]),"Incorrect channel count")
    return layout


def _band(bounds,parts):
    a,b=bounds
    if parts is None:return [a,b]
    require(type(parts)is list and len(parts)==2,"Expected a half-open local channel interval")
    start,end=map(as_int,parts)
    require(start<end<=b-a,"Cross-connection is outside its stream")
    return [a+start,a+end]


def groups(project,layout,plan,*,source_dir=None):
    """Compile directed cross-block connections into physical slice operations for Campaign."""
    spec=_layout(project,layout)
    if isinstance(plan,(str,Path)):
        p=Path(plan).resolve(strict=True)
        if source_dir is None:source_dir=p.parent
        plan=load(p)
    keys(plan,["links"],["label","limits","exclude","references","goals","start","seed","budget"])
    reader=Inputs(Path(source_dir or Path.cwd()),trusted=project.trusted)
    require(type(plan["links"])is list and plan["links"],"Supply one or more connections")
    result=[]
    names=set()
    for item in plan["links"]:
        keys(item,["name","stage","source","target","value"],["inputs","outputs","gain"])
        label=name_ok(item["name"])
        require(label not in names,"Duplicate connection label")
        names.add(label)
        k=as_int(item["stage"],"stage",0,len(spec["stages"])-1)
        s=spec["stages"][k]
        a,b=item["source"],item["target"]
        require(a!=b and a in spec["streams"]and b in spec["streams"],"Connect two distinct named streams")
        cols=_band(s["inputs"][a],item.get("inputs"))
        rows=_band(s["outputs"][b],item.get("outputs"))
        value=reader.read(item["value"],np.float64)
        shape=(rows[1]-rows[0],cols[1]-cols[0],*s["shape"][2:])
        require(value.shape==shape and np.any(value),"Connection shape or energy mismatch")
        gain=number(item.get("gain",1.))
        require(gain!=0,"Use a nonzero gain")
        op=dict(target=s["weight"],op="add",slice=[rows,cols]+[None]*(len(shape)-2),
                value=value.tolist(),scale=gain,label=label)
        result.append(dict(name=label,edits=[op]))
    reader.verify()
    settings={k:plan[k]for k in ("references","goals","start","seed","budget")if k in plan}
    return dict(groups=result,exclude=checked(plan.get("exclude",[])),
                limits=plan.get("limits",{"collateral":0,"erased":0}),**settings)


def connect(project,layout,plan,*,parent="base",source_dir=None,guards=None,max_drift=1.e-5):
    """Add cross-stream weights. Optional guards use the complete incoming feature vector at a dense stage."""
    config=groups(project,layout,plan,source_dir=source_dir)
    guards={}if guards is None else guards
    require(number(max_drift)>=0 and type(guards)is dict,"Choose a nonnegative guard budget")
    edits=[e for group in config["groups"]for e in group["edits"]]
    blocked=set(config["exclude"])
    targets={e["target"]for e in edits}
    observations={}
    for key,x in guards.items():
        require(key in targets,"Guard an edited weight name")
        blocked.update(training_keys(numeric(x).tolist()))
    def check(view):
        for key,x in guards.items():
            delta=view.response(key,x)
            observations[key]=float(np.abs(delta).max())
            require(observations[key]<=max_drift,"Stored cross-connection changed a protected response")
        return True
    if isinstance(plan,(str,Path)):plan=load(plan)
    rev=project.stage(dict(label=plan.get("label","Connect streams"),edits=edits,
                           exclude=sorted(blocked),limits=config["limits"]),parent=parent,validate=check)
    return dict(revision=rev,protected=observations,links=[g["name"]for g in config["groups"]])


def influence(project,layout,revision,examples,*,against="base",shifts=(1,-1),epsilon=1.e-6,scratch=None):
    """Measure cross-stream influence by replacing one input at a time.

    Replay a batch twice, then cyclically shift a single stream while holding
    the others fixed. Compare native output changes on the parent and edit.
    An effect demonstrates dependence on these examples, not task quality.
    """
    from .resident import checkout
    from .runners import Sequential
    from .evaluation import _request
    spec=_layout(project,layout)
    require(type(examples)is dict and set(examples)==set(spec["streams"]),
            "Provide one feature batch per named stream")
    names=spec["streams"]
    dtype=np.float32 if spec["precision"]=="F32"else np.float64
    values={k:numeric(examples[k],dtype)for k in names}
    require(all(t.ndim>=2 for t in values.values()),"Use batched features")
    n=len(values[names[0]])
    require(n>=3 and all(len(t)==n for t in values.values()),"Choose at least three aligned examples")
    require(shifts and all(type(q)is int and q%n!=0 for q in shifts)and len({q%n for q in shifts})==len(shifts),
            "Supply distinct nontrivial rotations")
    require(number(epsilon)>=0,"Set a nonnegative effect tolerance")
    def runtime(path):
        if spec["format"]=="onnx":
            lib=optional("onnxruntime","onnx")
            opts=lib.SessionOptions()
            opts.intra_op_num_threads=opts.inter_op_num_threads=1
            session=lib.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
            def run(batch):
                outputs=session.run(["output."+k for k in names],{"input."+k:t for k,t in batch.items()})
                return {k:numeric(v,np.float64)for k,v in zip(names,outputs)}
        else:
            layers=[{k:s[k]for k in ("weight","bias","activation")}for s in spec["stages"]]
            runner=Sequential(layers,task="values")
            def run(batch):
                matrix=np.concatenate([batch[k]for k in names],axis=1)
                panel=dict(context="isolated",cases=[dict(id=str(i),input=v.tolist())for i,v in enumerate(matrix)])
                rows=runner(path,_request(panel,n,0))["rows"]
                scores={v["id"]:v["answer"]for v in rows}
                y=numeric([scores[str(i)]for i in range(n)],np.float64)
                return {k:y[:,slice(*spec["stages"][-1]["outputs"][k])]for k in names}
        return run
    def observe(ref):
        with checkout(project,ref,scratch=scratch)as path:
            run=runtime(path)
            baseline=run(values)
            again=run(values)
            require(all(np.array_equal(again[k],baseline[k])for k in names),"Unstable outputs on identical inputs")
            rows=[]
            for source in names:
                changes={k:[]for k in names}
                controls=[]
                for q in shifts:
                    swapped=np.roll(values[source],q,axis=0)
                    controls.append(int(np.count_nonzero(np.any((swapped!=values[source]).reshape(n,-1),axis=1))))
                    result=run(dict(values,**{source:swapped}))
                    for target in names:
                        require(result[target].shape==baseline[target].shape,"Output shape changed")
                        changes[target].append((result[target]-baseline[target]).reshape(n,-1))
                require(all(controls),"An input rotation did not change observations")
                for target,stack in changes.items():
                    delta=np.stack(stack)
                    per=np.max(np.abs(delta),axis=2)
                    rows.append(dict(source=source,target=target,modified_inputs=list(controls),
                        affected=[int(np.count_nonzero(v>epsilon))for v in per],
                        peak=float(per.max()),rms=float(np.sqrt(np.mean(delta**2)))))
            del run
        return rows
    prior,trial=observe(against),observe(revision)
    gained=[[a["source"],a["target"]]for a,b in zip(prior,trial)
            if a["source"]!=a["target"]and not any(a["affected"])and all(b["affected"])]
    return dict(against=against,revision=revision,examples=n,shifts=list(shifts),epsilon=epsilon,
                before=prior,after=trial,new_dependencies=gained)


def audit(project,layout,revision="base",*,start=0,count=8):
    """Count active and changed physical coefficients by source and destination at each depth."""
    from .streaming import section
    spec=_layout(project,layout)
    stages=spec["stages"]
    start=as_int(start,"start stage",0,len(stages)-1)
    n=len(spec["streams"])
    count=as_int(count,"number of stages",1,64)
    require(min(count,len(stages)-start)*n*n<=65536,"Choose fewer stages at once")
    old=project.overlay("base")
    new=project.overlay(revision)
    records=[]
    for i in range(start,min(start+count,len(stages))):
        s=stages[i]
        key=s["weight"]
        slot=project.model.slot(key)
        r,c,*kernel=s["shape"]
        size=math.prod(kernel)
        ends=lambda names:np.asarray([s[names][k][1]for k in spec["streams"]],np.int64)
        ix=ends("inputs")
        iy=ends("outputs")
        counters=np.zeros((3,n*n),np.int64)
        energy=np.zeros(n*n,np.float64)
        pos=0
        for a,b in zip(old.blocks(key),new.blocks(key),strict=True):
            part=section(slot,len(a),pos)
            x=part.decode(a).ravel()
            y=part.decode(b).ravel()
            ij=(np.arange(len(y),dtype=np.int64)+pos)//size
            grid=iy.searchsorted(ij//c,side="right")*n+ix.searchsorted(ij%c,side="right")
            counters[0]+=np.bincount(grid,minlength=n*n)
            counters[1]+=np.bincount(grid[y!=0],minlength=n*n)
            counters[2]+=np.bincount(grid[x!=y],minlength=n*n)
            energy+=np.bincount(grid,weights=y.astype(float)**2,minlength=n*n)
            pos+=len(x)
        require(pos==r*c*size and np.isfinite(energy).all(),"Cannot measure all stored weights")
        rows=[]
        for j,target in enumerate(spec["streams"]):
            for k,source in enumerate(spec["streams"]):
                index=j*n+k
                total,active,changed=map(int,counters[:,index])
                rows.append(dict(source=source,target=target,total=total,active=active,changed=changed,
                                 rms=float(np.sqrt(energy[index]/total))))
        records.append(dict(stage=i,weight=key,shape=s["shape"],activation=s["activation"],cells=rows))
    project.verify_base()
    return dict(revision=revision,streams=spec["streams"],total=len(stages),stages=records,
                next=start+len(records)if start+len(records)<len(stages)else None)
