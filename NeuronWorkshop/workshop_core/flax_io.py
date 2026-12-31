"""Map Flax MessagePack state dictionaries directly to their stored byte ranges.

Supports ordinary array extensions and the Flax dictionary of sequential
chunks. Reads only structural headers and small strings. No Python object
hooks, Flax, JAX or framework imports. Metadata, numbers and unsupported
extensions remain unedited. Array bytes must use little-endian storage.

https://github.com/google/flax/blob/main/flax/serialization.py
https://github.com/msgpack/msgpack/blob/master/spec.md
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from .common import name_ok,require,shape_ok,WorkshopError
from .model import KINDS,Model,Slot

_KINDS={np.dtype(v).name:k for k,v in KINDS.items() if k not in ("BF16","F8_E4M3","F8_E5M2","F8_E8M0")}
_KINDS["bfloat16"]="BF16"
_CHUNKS="__msgpack_chunked_array__"
_OPAQUE=object()


@dataclass(frozen=True)
class _Bytes:
    pos:int
    size:int


@dataclass(frozen=True)
class _Tensor:
    shape:tuple
    dtype:str
    data:_Bytes


class _Reader:
    def __init__(self,f,size):
        self.f=f
        self.size=size
        self.count=0

    def read(self,n):
        data=self.f.read(n)
        require(len(data)==n,"Short MessagePack header")
        return data

    def integer(self,n,*,signed=False):
        return int.from_bytes(self.read(n),"big",signed=signed)

    def payload(self,n):
        begin=self.f.tell()
        require(0<=n<=self.size-begin,"Truncated MessagePack payload")
        self.f.seek(begin+n)
        return _Bytes(begin,n)

    def text(self,n):
        if n>16384:
            self.payload(n)
            return _OPAQUE
        return self.read(n).decode("utf8")

    def sequence(self,count,depth):
        require(count<=1_000_000,"Large MessagePack list")
        return [self.value(depth+1)for _ in range(count)]

    def mapping(self,count,depth):
        require(count<=1_000_000,"Large MessagePack map")
        result={}
        for _ in range(count):
            key=self.value(depth+1)
            require(type(key)is str and key not in result,"Expected distinct text keys in a Flax state")
            result[name_ok(key)]=self.value(depth+1)
        return result

    def extension(self,n,depth):
        code=self.integer(1,signed=True)
        if code not in (1,3):
            self.payload(n)
            return _OPAQUE
        end=self.f.tell()+n
        require(end<=self.size,"Short Flax extension")
        body=self.value(depth+1)
        require(self.f.tell()==end and type(body)is list and len(body)==3,"Bad Flax array record")
        shape,dtype,data=body
        shape=shape_ok(shape)
        require(type(dtype)is str and isinstance(data,_Bytes),"Bad Flax array fields")
        require(code==1 or not shape,"Scalar extension contains an array")
        require(dtype in _KINDS,"Unknown Flax element type")
        require(math.prod(shape)*np.dtype(KINDS[_KINDS[dtype]]).itemsize==data.size,"Wrong Flax payload size")
        return _Tensor(shape,_KINDS[dtype],data)

    def value(self,depth=0):
        self.count+=1
        require(depth<=96 and self.count<=4_000_000,"Oversized MessagePack structure")
        tag=self.integer(1)
        if tag<=0x7f:return tag
        if tag>=0xe0:return tag-256
        if tag<=0x8f:return self.mapping(tag&15,depth)
        if tag<=0x9f:return self.sequence(tag&15,depth)
        if tag<=0xbf:return self.text(tag&31)
        if tag==0xc0:return None
        if tag in (0xc2,0xc3):return tag==0xc3
        if 0xc4<=tag<=0xc6:return self.payload(self.integer(1<<(tag-0xc4)))
        if 0xc7<=tag<=0xc9:return self.extension(self.integer(1<<(tag-0xc7)),depth)
        if tag in (0xca,0xcb):
            self.read(4 if tag==0xca else 8)
            return _OPAQUE
        if 0xcc<=tag<=0xd3:return self.integer(1<<((tag-0xcc)%4),signed=tag>=0xd0)
        if 0xd4<=tag<=0xd8:return self.extension(1<<(tag-0xd4),depth)
        if 0xd9<=tag<=0xdb:return self.text(self.integer(1<<(tag-0xd9)))
        if tag in (0xdc,0xdd):return self.sequence(self.integer(2 if tag==0xdc else 4),depth)
        if tag in (0xde,0xdf):return self.mapping(self.integer(2 if tag==0xde else 4),depth)
        raise WorkshopError("Reserved MessagePack tag")


def _sequence(values):
    require(type(values)is dict and all(str(k)in values for k in range(len(values))),
            "Require consecutive numbered Flax dictionary slots")
    return [values[str(k)]for k in range(len(values))]


class Flax(Model):
    """A Flax serialization.to_bytes or msgpack_serialize file. Orbax folders require a native reader."""
    format="flax-msgpack"

    def __init__(self,path):
        super().__init__(path)
        self.info["byte_order"]="little"
        with self.path.open("rb")as f:
            reader=_Reader(f,self.path.stat().st_size)
            root=reader.value()
            require(f.tell()==reader.size,"Trailing MessagePack data")
        self._collect(root,())
        self.info["chunked"]=len(self._parts)

    def _collect(self,value,path):
        if isinstance(value,_Tensor):
            tensors=[value]
            shape=value.shape
        elif type(value)is dict and _CHUNKS in value:
            require(set(value)=={_CHUNKS,"shape","chunks"}and value[_CHUNKS] is True,
                    "Bad Flax chunk fields")
            shape=shape_ok(_sequence(value["shape"]))
            tensors=_sequence(value["chunks"])
            require(tensors and all(isinstance(v,_Tensor)and len(v.shape)==1
                    and v.dtype==tensors[0].dtype for v in tensors),"Inconsistent Flax chunk types")
        elif type(value)in (dict,list):
            for k,v in (value.items() if type(value)is dict else enumerate(value)):
                token=str(k).replace("~","~0").replace("/","~1")
                self._collect(v,(*path,token))
            return
        else:return
        parts=[(self.entry,t.data.pos,t.data.size)for t in tensors]
        total=sum(p[2]for p in parts)
        name="/".join(path)if path else "value"
        self.add_parts(Slot(name,shape,tensors[0].dtype,self.entry,parts[0][1],total),parts)
