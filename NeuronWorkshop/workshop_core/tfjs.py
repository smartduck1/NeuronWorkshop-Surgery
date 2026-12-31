"""Edit local TensorFlow.js Layers and GraphModel manifests without converter code.

Group shards are concatenated in manifest order. Only dense floating weights
are writable. Other arrays and graph assets are preserved as bytes. The file
layout and fixed codebook follow TensorFlow.js io/types.ts and io/io_utils.ts.
https://github.com/tensorflow/tfjs/tree/master/tfjs-core/src/io
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
import struct
import numpy as np
from .common import keys,load,number,relative,require,shape_ok
from .model import Model,Slot,KINDS


@dataclass(frozen=True)
class Linear(Slot):
    """Affine integer storage of a float array. Retain the writer's min and scale."""
    origin:float=0
    scale:float=1

    @property
    def editable(self):
        return self.size>0 and not self.locked

    def layout(self):
        return dict(super().layout(),quantization=dict(min=self.origin,scale=self.scale))

    def decode(self,raw):
        require(len(raw)==self.size and self.editable,"Invalid TensorFlow.js payload")
        # JS performs the multiply in double precision before writing Float32Array.
        v=np.frombuffer(raw,KINDS[self.kind]).astype(np.float64)
        with np.errstate(over="ignore"):
            a=(v*self.scale+self.origin).astype("<f4").reshape(self.shape)
        require(np.isfinite(a).all(),"Nonfinite quantized values")
        return a

    def encode(self,values,previous,*,protect=False):
        require(self.editable and values.shape==self.shape and np.isfinite(values).all(),"Invalid affine update")
        ref=self.decode(previous)
        data=np.frombuffer(previous,KINDS[self.kind]).copy().reshape(self.shape)
        change=values!=ref
        with np.errstate(over="ignore",invalid="ignore"):
            x=np.rint((values[change].astype(float)-self.origin)/self.scale)
        require(((x>=0)&(x<=np.iinfo(data.dtype).max)).all(),"Edit exceeds fixed TensorFlow.js quantization range")
        data[change]=x
        raw=data.tobytes()
        self.decode(raw)
        return raw


class _Group:
    def __init__(self,model,paths,seen):
        self.files=[]
        self.end=[]
        self.size=0
        self.model=model
        for value in paths:
            require(type(value)is str,"Invalid shard name")
            key=relative(value.removeprefix("./"))
            require(key!=model.entry and key not in seen,"Overlapping TensorFlow.js shard groups")
            seen.add(key)
            self.files.append(key)
            self.size+=model.add_file(key).stat().st_size
            self.end.append(self.size)

    def pieces(self,start,n):
        """Return all fragments including a scalar that straddles a shard boundary."""
        require(0<=start<=start+n<=self.size,"Truncated TensorFlow.js group")
        if n==0:
            i=len(self.files)-1 if start==self.size else bisect_right(self.end,start)
            return [(self.files[i],start-(self.end[i-1]if i else 0),0)]
        pos=start
        result=[]
        while pos<start+n:
            i=bisect_right(self.end,pos)
            width=min(start+n,self.end[i])-pos
            result.append((self.files[i],pos-(self.end[i-1]if i else 0),width))
            pos+=width
        return result

    def strings(self,start,count):
        require(4*count<=self.size-start,"Missing TensorFlow.js string data")
        pos=start
        for _ in range(count):
            prefix=bytearray()
            for key,offset,size in self.pieces(pos,4):
                with self.model.files[key].open("rb")as f:
                    f.seek(offset)
                    prefix.extend(f.read(size))
            require(len(prefix)==4,"Short string length")
            pos+=4+struct.unpack("<I",prefix)[0]
            require(pos<=self.size,"Truncated string")
        return pos-start


class TensorFlowJS(Model):
    """A local model.json or independent weights manifest, with every referenced shard."""
    format="tensorflow-js"

    def __init__(self,path):
        super().__init__(path)
        data=load(self.path,limit=256<<20)
        groups=data.get("weightsManifest") if type(data)is dict else data
        require(type(groups)is list and groups,
                "Expected a TensorFlow.js weightsManifest. For a raw binary map use the .wsp.json suffix.")
        self.info["groups"]=len(groups)
        if type(data)is dict:self.info["model_format"]=data.get("format")
        seen=set()
        for group in groups:
            keys(group,["weights","paths"])
            require(type(group["paths"])is list and group["paths"] and type(group["weights"])is list,
                    "List the group paths and weights")
            g=_Group(self,group["paths"],seen)
            pos=0
            for spec in group["weights"]:
                keys(spec,["name","shape","dtype"],["quantization","group"])
                shape=shape_ok(spec["shape"])
                dtype=spec["dtype"]
                cast={"float32":"F32","int32":"I32","complex64":"C64","bool":"BOOL"}
                flags="" if dtype=="float32" else "Non-floating model data"
                cls,args=Slot,{}
                if "quantization"in spec:
                    q=keys(spec["quantization"],["dtype"],["min","scale"])
                    require(dtype in ("int32","float32"),"Unsupported quantized TensorFlow.js target")
                    if q["dtype"]=="float16":
                        require(dtype=="float32","Float16 storage requires float32 output")
                        kind="F16"
                    else:
                        kind={"uint8":"U8","uint16":"U16"}.get(q["dtype"])
                        require(kind and "min"in q and "scale"in q,"Missing or unknown TensorFlow.js codebook")
                        low,scale=number(q["min"]),number(q["scale"])
                        require(scale>=0,"Negative quantization scale")
                        if dtype=="float32":
                            cls,args=Linear,dict(origin=low,scale=scale)
                            if scale==0:flags="Constant codebook"
                elif dtype=="string":
                    kind="TFJS_STRING"
                else:
                    require(dtype in cast,"Unsupported TensorFlow.js storage")
                    kind=cast[dtype]
                if spec.get("group")=="optimizer":flags="Optimizer state"
                n=math.prod(shape)
                size=g.strings(pos,n)if kind=="TFJS_STRING"else n*np.dtype(KINDS[kind]).itemsize
                chunks=g.pieces(pos,size)
                self.add_parts(cls(spec["name"],shape,kind,chunks[0][0],chunks[0][1],size,flags,**args),chunks)
                pos+=size
            require(pos==g.size,"Unidentified bytes at the end of a TensorFlow.js weight group")
        self.info.update(shards=len(seen),spanning_tensors=len(self._parts))
