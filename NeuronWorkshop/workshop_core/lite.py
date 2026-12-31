"""Read inline, dense TFLite constants and run trusted local LiteRT models on CPU.

The FlatBuffer layout comes from TensorFlow's published schema
https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs
Only tensor data ranges change. Shared, variable and metadata buffers are not
independently writable. For affine integer tensors the original scales and zero
points are fixed. We refuse out-of-range edits instead of saturating them.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass,replace
import math
import mmap

import numpy as np

from .common import as_int,digest,name_ok,optional,require,shape_ok
from .model import KINDS,Model,Slot


@dataclass(frozen=True)
class Affine(Slot):
    """Read and write dequantized values, also for partial tiles crossing channel boundaries."""
    scales:tuple=()
    zero:tuple=()
    step:int=1
    position:int=0
    @property
    def editable(self):
        return self.size>0 and not self.locked

    def layout(self):
        return dict(super().layout(),quantization=dict(channels=len(self.scales),stride=self.step,
                    fingerprint=digest([self.scales,self.zero])))

    def tile(self,shape,size,position):
        return replace(self,shape=shape,size=size,position=position)

    def _params(self):
        if len(self.scales)==1:return self.scales[0],self.zero[0]
        ids=(np.arange(math.prod(self.shape),dtype=np.int64)+self.position)//self.step%len(self.scales)
        return np.asarray(self.scales,np.float32)[ids],np.asarray(self.zero,np.float32)[ids]

    def decode(self,raw):
        require(self.editable and len(raw)==self.size,"Invalid quantized constant")
        scale,zero=self._params()
        values=(np.frombuffer(raw,KINDS[self.kind]).astype(np.float32)-zero)*scale
        require(np.isfinite(values).all(),"Nonfinite dequantized weight")
        return values.astype(np.float32,copy=False).reshape(self.shape)

    def encode(self,values,previous,*,protect=False):
        require(self.editable and values.shape==self.shape and np.isfinite(values).all(),
                "Invalid affine edit")
        scale,zero=self._params()
        info=np.iinfo(KINDS[self.kind])
        raw=np.rint(values.ravel().astype(float)/scale)+zero
        require((raw>=info.min).all() and (raw<=info.max).all(),"Edit is outside the fixed integer range")
        return raw.astype(KINDS[self.kind]).tobytes()


def _kind(tflite):
    return {getattr(tflite.TensorType,key):value for key,value in [
        ("FLOAT32","F32"),("FLOAT16","F16"),("BFLOAT16","BF16"),("FLOAT64","F64"),
        ("INT8","I8"),("INT16","I16"),("INT32","I32"),("INT64","I64"),
        ("UINT8","U8"),("UINT16","U16"),("UINT32","U32"),("UINT64","U64"),("BOOL","BOOL")]
        if hasattr(tflite.TensorType,key)}


def _affine(info,kind,shape):
    if kind not in ("I8","U8","I16")or info is None or info.DetailsType()!=0 or info.ScaleLength()<1:
        return None
    n=info.ScaleLength()
    axis=info.QuantizedDimension()
    if n>1:
        require(0<=axis<len(shape) and shape[axis]==n,"Invalid per-axis quantization")
    require(n<=max((1,*shape)) and info.ZeroPointLength() in (1,n),"Missing integer zero points")
    scales=tuple(float(x)for x in info.ScaleAsNumpy())
    zeros=tuple(int(x)for x in info.ZeroPointAsNumpy())
    if len(zeros)==1:zeros*=n
    limits=np.iinfo(KINDS[kind])
    require(all(math.isfinite(v)and v>0 for v in scales)and
            all(limits.min<=v<=limits.max for v in zeros),"Invalid affine quantization")
    return dict(scales=scales,zero=zeros,step=math.prod(shape[axis+1:])if n>1 else 1)


class Lite(Model):
    """Inline TFL3 constants with exact names where unique. Other buffers are preserved."""
    format="tflite"

    def __init__(self,path):
        super().__init__(path)
        schema=optional("tflite","lite")
        with self.path.open("rb")as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as buf:
            require(len(buf)>=12 and schema.Model.ModelBufferHasIdentifier(buf,0),"Expected TFL3 model")
            root=schema.Model.GetRootAs(buf,0)
            require(root.Version()==3,"Unsupported LiteRT schema")
            self._collect(root,schema,buf)

    def _collect(self,root,schema,buf):
        kinds=_kind(schema)
        total=root.BuffersLength()
        require(0<total<=min(4_000_000,len(buf)//4)and
                0<root.SubgraphsLength()<=min(65535,len(buf)//4),"Invalid LiteRT graph table")
        refs=Counter()
        def metadata(k):
            require(0<=k<total,"Invalid metadata buffer")
            refs[k]+=1
        for k in range(root.MetadataLength()):metadata(root.Metadata(k).Buffer())
        for k in range(root.MetadataBufferLength()):metadata(root.MetadataBuffer(k))
        items=[]
        names=Counter()
        skipped=Counter()
        for g in range(root.SubgraphsLength()):
            graph=root.Subgraphs(g)
            require(graph.TensorsLength()<=min(4_000_000,len(buf)//4),"Invalid LiteRT tensor count")
            for i in range(graph.TensorsLength()):
                t=graph.Tensors(i)
                key=t.Buffer()
                require(0<=key<total,"Tensor references unknown buffer")
                b=root.Buffers(key)
                if b.Offset()or b.Size():
                    skipped["external"]+=1
                    continue
                size=b.DataLength()
                if not size:continue
                refs[key]+=1
                if t.Sparsity()is not None or t.Type()not in kinds:
                    skipped["sparse or unsupported"]+=1
                    continue
                require(0<=t.ShapeLength()<=64,"Invalid rank")
                shape=shape_ok([int(t.Shape(j))for j in range(t.ShapeLength())])
                kind=kinds[t.Type()]
                require(math.prod(shape)*np.dtype(KINDS[kind]).itemsize==size,"Constant byte count differs")
                name=(t.Name()or b"").decode("utf-8")
                name=name.strip()or f"sg{g}/tensor{i}"
                name_ok(name)
                names[name]+=1
                # DataAsNumpy is a view into our read-only mapping. Do not retain it past this call.
                start=int(b.DataAsNumpy().ctypes.data-np.frombuffer(buf,dtype="u1").ctypes.data)
                require(8<=start<=len(buf)-size,"Invalid inline tensor range")
                config=_affine(t.Quantization(),kind,shape)
                items.append((key,name,g,i,shape,kind,start,size,config,t.IsVariable()))
        used=set()
        for key,name,g,i,shape,kind,start,size,config,variable in items:
            if key in used:continue
            used.add(key)
            if names[name]>1:name=f"sg{g}/tensor{i}/{name}"
            reason=""
            if key==0 or refs[key]>1:reason="Shared, reserved or metadata buffer"
            elif variable:reason="Stateful variable"
            elif not config and kind not in ("F32","F16","F64","BF16"):
                reason="Integer or control tensor without supported quantization"
            cls=Affine if config else Slot
            self.add(cls(name,shape,kind,self.entry,start,size,reason,**(config or {})))
        self.info.update(skipped=dict(skipped),subgraphs=int(root.SubgraphsLength()),
                         quantized=[x.name for x in self.slots.values()if isinstance(x,Affine)])


class LiteRuntime:
    """CPU runner for models with a batch axis. Input and output represent real numerical values."""
    def __init__(self,*,output=None,task="class"):
        require(task in ("class","values"),"Unknown output policy")
        if output is not None:name_ok(output)
        self.output,self.task=output,task
        self.identity=digest(["litert.cpu.v1",output,task])

    @staticmethod
    def _params(spec):
        q=spec["quantization_parameters"]
        scale=np.asarray(q["scales"],np.float64)
        zero=np.asarray(q["zero_points"],np.float64)
        if not len(scale):return None
        require(len(zero)in (1,len(scale))and (scale>0).all()and np.isfinite(scale).all(),
                "Invalid input or output quantization")
        rank=len(spec["shape"])
        axis=as_int(int(q["quantized_dimension"]),"quantized dimension",0,rank-1)
        shape=[1]*rank
        shape[axis]=len(scale)
        return scale.reshape(shape),np.broadcast_to(zero,scale.shape).reshape(shape)

    def __call__(self,path,request):
        from .runners import batches,classify,response
        from .edits import numeric
        module=optional("ai_edge_litert.interpreter","lite")
        engine=module.Interpreter(model_path=str(path),num_threads=1)
        specs=engine.get_input_details()
        require(specs,"No LiteRT input")
        names={s["name"]for s in specs}
        require(len(names)==len(specs),"Ambiguous LiteRT input names")
        rows=[]
        for items in batches(request):
            feeds={}
            for spec in specs:
                values=[]
                for item in items:
                    value=item["input"]
                    if type(value)is dict:
                        require(set(value)==names,"LiteRT input names differ")
                        value=value[spec["name"]]
                    else:require(len(names)==1,"Provide all inputs by name")
                    values.append(value)
                raw=numeric(values)
                target=tuple(map(int,spec["shape_signature"]))
                require(len(target)==raw.ndim and all(a<0 or a==b for a,b in zip(target,raw.shape)),
                        "Use the declared LiteRT input dimensions and a compatible batch size")
                engine.resize_tensor_input(spec["index"],raw.shape,strict=True)
                q=self._params(spec)
                if q is not None:raw=np.rint(raw/q[0])+q[1]
                dtype=np.dtype(spec["dtype"])
                require(dtype.kind in "fiu","This runner expects numeric LiteRT inputs")
                cast=raw.astype(dtype)
                require(np.isfinite(cast).all() and (dtype.kind=="f"or np.array_equal(raw,cast)),
                        "Input exceeds the native LiteRT range")
                feeds[spec["index"]]=cast
            engine.allocate_tensors()
            for k,v in feeds.items():engine.set_tensor(k,v)
            engine.invoke()
            outputs=engine.get_output_details()
            if self.output is not None:outputs=[o for o in outputs if o["name"]==self.output]
            require(outputs,"Unknown LiteRT output")
            out=outputs[0]
            values=engine.get_tensor(out["index"])
            q=self._params(out)
            if q is not None:values=(values.astype(np.float64)-q[1])*q[0]
            rows+=classify(items,values,task=self.task)
        return response(request,rows)
