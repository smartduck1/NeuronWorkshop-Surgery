"""Plan a mixed-precision ONNX export from named weights and optional calibration features.

This writes standard Cast and Mul nodes. The byte budget covers
selected stored tensor payloads, including scales. The exact serialized file
length is reported separately. Per-tensor errors do not certify end-to-end
quality. Use an ArchiveProject and run native evaluation before delivery.

https://onnx.ai/onnx/operators/onnx__Cast.html
https://onnx.ai/onnx/operators/onnx__Mul.html
"""
from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np

from workshop_core.archive import ArchiveProject
from workshop_core.common import as_int,digest,keys,load,name_ok,number,optional,require,sha,write_new
from workshop_core.edits import Inputs,numeric
from workshop_core.graph import Composer,_load
from workshop_core.resident import checkout
from workshop_lab.core.mixed_quant_export import q8_codes,parse_layers

__all__=["q8_codes","parse_layers","candidates","allocate","build_mixed","stage_mixed"]


def _convert(w,kind,axis):
    if kind=="F32":
        return w,None,w
    if kind=="F16":
        with np.errstate(over="ignore"):
            half=w.astype("<f2")
        if not np.isfinite(half).all():return None
        return half,None,half.astype("<f4")
    require(kind in ("INT8","INT4"),"Choose F32, F16, INT8 or INT4")
    limit=127 if kind=="INT8"else 7
    reduce=tuple(i for i in range(w.ndim)if i!=axis)
    peak=np.max(np.abs(w),axis=reduce,keepdims=True)
    scale=np.maximum(peak.astype(np.float64)/limit,np.finfo(np.float32).tiny).astype("<f4")
    codes=np.clip(np.rint(w.astype(np.float64)/scale),-limit,limit).astype("i1")
    with np.errstate(over="ignore"):
        stored=codes.astype("<f4")*scale
    if not np.isfinite(stored).all():return None
    return codes,scale.ravel(),stored


def _nbytes(kind,codes,scale):
    if scale is None:return codes.nbytes
    return (codes.nbytes if kind=="INT8" else (codes.size+1)//2)+scale.nbytes


def _metrics(w,stored,samples,axis):
    delta=stored.astype(np.float64)-w
    power=float(np.mean(delta**2))
    target=float(np.mean(np.square(w,dtype=np.float64)))
    if samples is not None:
        require(w.ndim==samples.ndim==2 and samples.shape[1]==w.shape[1-axis],
                "Use calibration rows with one entry per input feature")
        source=w.T if axis==0 else w
        change=delta.T if axis==0 else delta
        power=target=0.
        for n in range(0,len(samples),256):
            block=samples[n:n+256]
            power+=float(np.sum((block@change)**2))
            target+=float(np.sum((block@source)**2))
        power/=len(samples)*w.shape[axis]
        target/=len(samples)*w.shape[axis]
    require(np.isfinite([power,target]).all(),"Invalid reconstructed response")
    return dict(max_abs=float(np.max(np.abs(delta))),mse=power,relative_mse=power/max(target,1e-30),
                erased=int(np.count_nonzero((w!=0)&(stored==0))),
                changed=int(np.count_nonzero(w!=stored)))


def candidates(weight,*,choices=("F32","F16","INT8"),axis=0,samples=None,importance=1.,
               max_abs=None,max_erased=None):
    """Return competing representations with their realized storage and distortion.

    axis selects independent output channels. samples, when supplied, changes
    the objective from element error to the layer response on those inputs.
    """
    x=numeric(weight)
    require(x.dtype==np.dtype("<f4") and x.ndim>=1,"Start with a float32 vector or array")
    as_int(axis,"quantization axis",0,x.ndim-1)
    require(type(choices)in (tuple,list)and choices and len(choices)==len(set(choices)),"Supply distinct choices")
    require(number(importance)>0,"Importance must be positive")
    if samples is not None:samples=numeric(samples,np.float64)
    if max_abs is not None:require(number(max_abs)>=0,"Invalid absolute bound")
    if max_erased is not None:as_int(max_erased,"new zero budget")
    items=[]
    for name in choices:
        converted=_convert(x,name,axis)
        if converted is None:continue
        code,scale,actual=converted
        fields=_metrics(x,actual,samples,axis)
        if (max_abs is not None and fields["max_abs"]>max_abs)or (
                    max_erased is not None and fields["erased"]>max_erased):continue
        items.append(dict(method=name,bytes=_nbytes(name,code,scale),axis=axis,**fields,
                          penalty=number(fields["relative_mse"]*importance),
                          objective="responses"if samples is not None else "weights"))
    require(items,"No precision choice respects the requested bounds")
    return items


def allocate(options,budget,*,max_states=100000):
    """Exact multiple-choice resource allocation by Pareto pruning.

    Drop a configuration only when another has no higher error and uses no
    more space. Stop with an explicit diagnostic if the remaining set is large.
    """
    as_int(budget,"selected tensor bytes",1)
    as_int(max_states,"maximum frontier size",1,2_000_000)
    require(type(options)is dict and options,"Provide precision choices")
    keys0=sorted(options)
    best={0:(0.,())}
    for key in keys0:
        name_ok(key)
        group=options[key]
        require(group,"No choices for a weight")
        possible={}
        for i,v in enumerate(group):
            length=as_int(v["bytes"],"payload bytes",1)
            price=number(v["penalty"])
            require(price>=0,"Negative penalty")
            for before,(score,schedule) in best.items():
                size=before+length
                if size>budget:continue
                result=(number(price+score),schedule+(i,))
                old=possible.get(size)
                if old is None or result<old:possible[size]=result
        best={}
        floor=float("inf")
        for size in sorted(possible):
            if possible[size][0]<floor:
                floor=possible[size][0]
                best[size]=possible[size]
        require(best,"No precision schedule fits the selected tensor budget")
        require(len(best)<=max_states,"Large exact frontier. Partition the layer set or adjust the bounds.")
    total=max(best)
    score,schedule=best[total]
    return dict(bytes=total,penalty=score,budget=budget,frontier=len(best),
                selected={k:options[k][i]for k,i in zip(keys0,schedule,strict=True)})


def _pack4(values):
    nibbles=values.ravel().astype("u1")&15
    if len(nibbles)%2:nibbles=np.append(nibbles,np.uint8(0))
    return (nibbles[::2]|(nibbles[1::2]<<4)).tobytes()


def build_mixed(raw,plan,*,source_dir=None):
    """Compile an inline standard ONNX model. Return (new graph bytes, audited schedule)."""
    if isinstance(plan,(str,Path)):
        path=Path(plan)
        if source_dir is None:source_dir=path.resolve(strict=True).parent
        plan=load(path)
    keys(plan,["weights"],["budget","label","max_states","max_file_bytes"])
    require(type(plan["weights"])is dict and plan["weights"],"Select the weights to rewrite")
    onnx=optional("onnx","onnx")
    c=Composer(_load(raw))
    params={t.name:t for t in c.g.initializer}
    reserved={k for node in c.g.node if node.op_type in ("QuantizeLinear","DequantizeLinear")
              for k in node.input}
    inputs=Inputs(Path(source_dir or Path.cwd()))
    choices={}
    for key,spec in plan["weights"].items():
        require(key in params and key not in reserved,"Unknown or already quantized weight "+key)
        tensor=params[key]
        require(tensor.data_type==onnx.TensorProto.FLOAT,"Only float32 source constants are supported")
        keys(spec,["choices"],["axis","importance","max_abs","max_erased","samples"])
        spec=dict(spec)
        if "INT4" in spec["choices"]:
            require(c.version>=21 and c.model.ir_version>=10,
                    "INT4 requires a graph already exported at opset 21 or newer and IR 10 or newer")
        if "samples"in spec:spec["samples"]=inputs.read(spec["samples"],np.float64)
        choices[key]=candidates(onnx.numpy_helper.to_array(tensor),**spec)
    original=sum(np.prod(params[key].dims,dtype=object)*4 for key in choices)
    ceiling=plan.get("budget",int(original))
    decision=allocate(choices,ceiling,max_states=plan.get("max_states",100000))
    new={k:v for k,v in decision["selected"].items()if v["method"]!="F32"}
    require(new,"The precision plan selected only original values")
    nodes=list(c.g.node)
    del c.g.node[:]
    for key,item in new.items():
        tensor=params[key]
        m=item["method"]
        code,scale,expected=_convert(onnx.numpy_helper.to_array(tensor),m,item["axis"])
        if m=="F16":
            c.op("Cast",c.const(code),to=onnx.TensorProto.FLOAT,outputs=[key])
        else:
            if m=="INT8":
                packed=c.const(code)
            else:
                packed=c.fresh()
                q=onnx.TensorProto(name=packed,data_type=onnx.TensorProto.INT4,dims=code.shape,
                                   raw_data=_pack4(code))
                require(np.array_equal(onnx.numpy_helper.to_array(q).astype("i1"),code),
                        "INT4 bit packing failed")
                c.g.initializer.append(q)
            # A DequantizeLinear + MatMul pair can fuse into MatMulNBits. Some
            # providers then round the input as well. Request a storage-only
            # conversion explicitly, so the original floating arithmetic stays.
            dims=[1]*code.ndim
            dims[item["axis"]]=len(scale)
            decoded=c.op("Cast",packed,to=onnx.TensorProto.FLOAT)
            c.op("Mul",decoded,c.const(scale.reshape(dims)),outputs=[key])
        item["reconstructed_sha256"]=sha(expected.astype("<f4").tobytes())
    c.g.node.extend(nodes)
    keep=[t for t in c.g.initializer if t.name not in new]
    del c.g.initializer[:]
    c.g.initializer.extend(keep)
    inputs.verify()
    result=c.model.SerializeToString()
    if "max_file_bytes"in plan:
        require(len(result)<=as_int(plan["max_file_bytes"],"maximum file size",1),
                "Graph metadata exceeded the complete file budget")
    after=_load(result)
    # Editing one matrix must never change the stored data of a neighbouring initializer.
    final={t.name:t.SerializeToString()for t in after.graph.initializer}
    for k in params.keys()-new.keys():
        require(final.get(k)==params[k].SerializeToString(),"Unrelated constant changed")
    for k,v in decision["selected"].items():
        require(v["bytes"]>0,"Empty stored array")
    data=dict(type="workshop.precision.v1",**decision,original_payload=int(original),
              before_bytes=len(raw),after_bytes=len(result),input=sha(raw),output=sha(result),
              graded=False,options=choices)
    return result,dict(**data,id=digest(data))


def stage_mixed(project,plan,*,parent="base",scratch=None,source_dir=None):
    """Record a new standalone graph as one structural checkpoint, ready for replay and bake."""
    require(isinstance(project,ArchiveProject),"Use a structural archive for graph edits")
    if isinstance(plan,(str,Path)):
        path=Path(plan)
        if source_dir is None:source_dir=path.resolve(strict=True).parent
        plan=load(path)
    with checkout(project,parent,scratch=scratch)as model, tempfile.TemporaryDirectory(
            prefix="workshop-precision-",dir=scratch)as d:
        require(model.is_file()and model.suffix.lower()==".onnx","Select an inline ONNX file")
        updated,report=build_mixed(model.read_bytes(),plan,source_dir=source_dir)
        candidate=Path(d)/model.name
        write_new(candidate,updated)
        rev=project.stage(candidate,parent=parent,label=plan.get("label","Mixed precision"))
        project.verify(rev)
    return dict(revision=rev,report=report)
