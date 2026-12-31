"""Bounded working sets for direct file storage and compressed patch streams.

One row tile at a time, including packed quantization blocks. A streamed
revision uses exactly the same XOR and endpoint format as an in-memory edit.
Dense factors and the coordinate list must fit in memory.
"""
from __future__ import annotations

from contextlib import ExitStack,closing
from dataclasses import replace
import hashlib
import math
import zlib
import struct
import numpy as np

from .common import WorkshopError,as_int,hashfile,keys,name_ok,number,require,sync_file
from .model import QUANT
from .edits import execute,shape_as,Metrics

ELEMENTS=262144


def geometry(slot):
    if hasattr(slot,"granularity"):return slot.granularity()
    if slot.kind in QUANT:
        from .gguf_io import DIMS
        return DIMS[slot.kind]
    return 1,slot.size//math.prod(slot.shape)


def stride(slot):
    unit,width=geometry(slot)
    if len(slot.shape)==2 and slot.shape[-1]<=ELEMENTS and slot.shape[-1]%unit==0:
        unit,width=slot.shape[-1],slot.shape[-1]//unit*width
    return max(1,ELEMENTS//unit)*width


def section(slot,n,position=0):
    unit,width=geometry(slot)
    require(n%width==0,"Unaligned payload")
    count=n//width*unit
    shape=(count,)
    if len(slot.shape)==2 and count%slot.shape[-1]==0:
        shape=(count//slot.shape[-1],slot.shape[-1])
    if hasattr(slot,"tile"):return slot.tile(shape,n,position)
    return replace(slot,size=n,shape=shape)


def _xor(x,y):
    return np.bitwise_xor(np.frombuffer(x,"u1"),np.frombuffer(y,"u1")).tobytes()


_SPARSE=b"NWX\x01"
_SPAN=struct.Struct("<QI")


def _write_spans(f,offset,raw):
    # Amortize the header over adjacent edits and across short gaps.
    ids=np.flatnonzero(np.frombuffer(raw,dtype=np.uint8))
    if not len(ids):return
    breaks=np.flatnonzero(np.diff(ids)>_SPAN.size)+1
    starts=np.r_[0,breaks]
    ends=np.r_[breaks,len(ids)]-1
    for left,right in zip(ids[starts],ids[ends]):
        start,end=int(left),int(right)+1
        f.write(_SPAN.pack(offset+start,end-start))
        f.write(raw[start:end])


def _spans(path,info,chunk):
    """Reassemble a sorted sparse XOR while accepting arbitrary read boundaries."""
    require(hashfile(path)==info["xor"],"Damaged sparse payload")
    size=info["bytes"]
    with path.open("rb")as f:
        require(f.read(len(_SPARSE))==_SPARSE,"Bad sparse stream")
        def read_header(previous):
            raw=f.read(_SPAN.size)
            if not raw:return size,0
            require(len(raw)==_SPAN.size,"Incomplete sparse span header")
            start,n=_SPAN.unpack(raw)
            require(previous<=start<size and 0<n<=size-start,"Overlapping or invalid sparse span")
            return start,n
        start,n=read_header(0)
        require(n,"Empty sparse stream")
        for base in range(0,size,chunk):
            stop=min(base+chunk,size)
            buf=bytearray(stop-base)
            while start<stop:
                length=min(stop-start,n)
                raw=f.read(length)
                require(len(raw)==length,"Incomplete sparse data")
                buf[start-base:start-base+length]=raw
                n-=length
                start+=length
                if not n:start,n=read_header(start)
            yield buf
        require(n==0 and not f.read(1),"Trailing sparse data")


def _patch(path,info,chunk):
    """Read one bounded sparse stream or zlib member. Reject tails and zip bombs."""
    with path.open("rb")as f:
        sparse=f.read(len(_SPARSE))==_SPARSE
    if sparse:
        yield from _spans(path,info,chunk)
        return
    try:
        yield from _dense(path,info,chunk)
    except zlib.error as exc:
        raise WorkshopError("Damaged compressed revision payload") from exc


def _dense(path,info,chunk):
    crc=hashlib.sha256()
    decoder=zlib.decompressobj()
    size=info["bytes"]
    part=b""
    with path.open("rb")as f:
        while size:
            target=min(chunk,size)
            out=bytearray()
            while len(out)<target:
                require(not decoder.eof,"Short revision payload")
                if not part:
                    part=f.read(65536)
                    require(part,"Truncated revision stream")
                    crc.update(part)
                out.extend(decoder.decompress(part,target-len(out)))
                part=decoder.unconsumed_tail
            size-=target
            yield out
        while not decoder.eof:
            if not part:
                part=f.read(65536)
                require(part,"Missing revision trailer")
                crc.update(part)
            require(not decoder.decompress(part,1),"Excessive revision payload")
            part=decoder.unconsumed_tail
        require(not part and not decoder.unused_data and not f.read(1),"Trailing revision payload")
    require(crc.hexdigest()==info["xor"],"Damaged revision payload")


def chunks(overlay,key):
    """Verify every link in a stored chain while serving aligned ranges."""
    model=overlay.model
    slot=model.slot(key)
    size=stride(slot)
    path=overlay.by_name.get(key,())
    if not path:
        yield from model.blocks(key,size)
        return
    order=("after","before")if overlay.reverse else ("before","after")
    hashes=[hashlib.sha256() for _ in range(1+len(path))]
    expected=[path[0][2][order[0]]]
    with ExitStack()as stack:
        layers=[]
        for rev,index,row in path:
            require(row[order[0]]==expected[-1],"Broken revision chain")
            expected.append(row[order[1]])
            data=_patch(overlay.ledger.payload(rev,index),row,size)
            layers.append(stack.enter_context(closing(data)))
        position=0
        for base in model.blocks(key,size):
            hashes[0].update(base)
            result=base
            for obj,decoder in zip(hashes[1:],layers):
                offset=next(decoder,None)
                require(offset is not None and len(offset)==len(result),"Wrong revision extent")
                result=_xor(result,offset)
                obj.update(result)
            section(slot,len(result),position).decode(result)
            unit,width=geometry(slot)
            position+=len(result)//width*unit
            yield result
        for decoder in layers:
            require(next(decoder,None)is None,"Excess data in revision")
    require([h.hexdigest()for h in hashes]==expected,"A stored tensor endpoint differs")


def checksum(overlay,name):
    h=hashlib.sha256()
    for data in chunks(overlay,name):h.update(data)
    return h.hexdigest()


def difference(a,b,key):
    slot=a.model.slot(key)
    highest=-1.
    first=position=swaps=0
    for x,y in zip(chunks(a,key),chunks(b,key),strict=True):
        local=section(slot,len(x),position)
        if x!=y:
            distance=np.abs(local.decode(x).astype(float)-local.decode(y).astype(float)).ravel()
            swaps+=int(np.count_nonzero(distance))
            if distance.max()>highest:
                highest=float(distance.max())
                first=position+int(distance.argmax())
        position+=math.prod(local.shape)
    if highest<0:return None
    return dict(name=key,changed=swaps,max_abs=highest,
                index=list(map(int,np.unravel_index(first,slot.shape))))


def can_stream(slot,ops):
    if slot.offset is None or math.prod(slot.shape)<=ELEMENTS:return False
    for op in ops:
        kind=op.get("op")
        if "slice"in op:
            sl=op["slice"]
            if (kind not in ("set","scale","add","blend","clamp") or type(sl)is not list
                or len(sl)!=len(slot.shape) or any(type(i)is not int for i in sl)):return False
        elif kind in ("low_rank","fold"):
            if kind=="fold" and op.get("transpose") and op.get("rule")in ("dora","loha","lokr"):return False
            if len(slot.shape)!=2 or slot.shape[-1]>ELEMENTS:return False
            u,v=geometry(slot)
            if (stride(slot)//v*u)%slot.shape[-1]:return False
        elif kind in ("add","set") and op.get("broadcast") is True:continue
        elif kind not in ("scatter","clamp","scale"):return False
    return True


def _flat(slot,coords):
    require(type(coords)is list and len(coords)==len(slot.shape),"Invalid coordinate list")
    k=0
    for i,n in zip(coords,slot.shape):
        k=k*n+as_int(i,"index",maximum=n-1)
    return k


def _compile(slot,ops,inputs):
    dtype=np.float64 if slot.kind=="F64"else np.float32
    plan=[]
    unit,length=geometry(slot)
    tile=stride(slot)//length*unit
    for op in ops:
        kind=op["op"]
        if "label"in op:
            name_ok(op["label"])
        if "slice"in op:
            absolute=_flat(slot,op["slice"])
            plan.append(("point",(absolute//tile,absolute%tile,op)))
        elif kind=="scatter":
            keys(op,["op","target","indices","value"],["label","mode","scale"])
            coords=op["indices"]
            require(type(coords)is list and coords,"Expected coordinate list")
            mode=op.get("mode","add")
            require(mode in ("set","add") and (mode=="add" or "scale"not in op),"Invalid scatter mode")
            scale=number(op.get("scale",1.))
            array=shape_as(inputs.read(op["value"],dtype),(len(coords),))
            tasks={}
            for p,v in zip(coords,array):
                block,offset=divmod(_flat(slot,p),tile)
                items=tasks.setdefault(block,{})
                require(offset not in items,"Repeated coordinate")
                items[offset]=v
            plan.append(("sparse",(tasks,mode,scale)))
        elif kind=="fold":
            from .fold import compile_kernel
            plan.append(("adapter",compile_kernel(slot.shape,dtype,op,inputs)))
        elif kind=="low_rank":
            keys(op,["op","target","B","A"],["label","scale","alpha","transpose"])
            a=inputs.read(op["A"],dtype)
            b=inputs.read(op["B"],dtype)
            flip=op.get("transpose",False)
            require(type(flip)is bool and a.ndim==b.ndim==2 and b.shape[1]==a.shape[0] and
                    (b.shape[0],a.shape[1])==(slot.shape[::-1] if flip else slot.shape),
                    "Low-rank factor mismatch")
            plan.append(("rank",(dict(op,A=a,B=b),flip)))
        else:
            plan.append(("all",op))
    return plan


def _edit(work,plan,i,start,inputs):
    flat=work.reshape(-1)
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        for op,data in plan:
            if op=="sparse":
                tasks,mode,scale=data
                changes=tasks.get(i)
                if changes:
                    idx=np.fromiter(changes,dtype=np.intp)
                    values=np.fromiter(changes.values(),dtype=work.dtype)
                    flat[idx]=values if mode=="set"else flat[idx]+values*scale
            elif op=="adapter":
                data.apply(work,start//work.shape[1])
            elif op=="rank":
                base,flip=data
                first=start//work.shape[1]
                sl=slice(first,first+len(work))
                update=dict(base,A=base["A"][:,sl])if flip else dict(base,B=base["B"][sl])
                execute(work,update,inputs)
            elif op=="point":
                block,idx,command=data
                if i==block:
                    execute(flat,dict(command,slice=[idx]),inputs)
            else:
                execute(work,data,inputs)
    require(np.isfinite(work).all(),"Nonfinite streaming result")


class _Lane:
    """One independent destination within a shared pass over an input tensor."""
    def __init__(self,stack,path,slot,ops,inputs,limits):
        self.path=path
        self.plan=_compile(slot,ops,inputs)
        self.inputs=inputs
        self.limits=limits
        self.dest=stack.enter_context(path.open("xb"))
        self.right=None
        self.metrics=Metrics()
        self.active=None
        if all(k in ("sparse","point")for k,_ in self.plan):
            self.active=set()
            for k,data in self.plan:
                if k=="point":self.active.add(data[0])
                else:self.active.update(data[0])
        sparse=self.active is not None and sum(len(o.get("indices",[0]))for o in ops)*64<slot.size
        self.compress=None if sparse else zlib.compressobj(level=6)
        if sparse:self.dest.write(_SPARSE)

    def accept(self,left,local,old,before,i,offset,start):
        if self.active is not None and i not in self.active:
            new=old
            self.metrics.n+=before.size
        else:
            work=before.astype(np.float64 if local.kind=="F64"else np.float32,copy=True)
            _edit(work,self.plan,i,start,self.inputs)
            if np.array_equal(work,before):
                new=old
                self.metrics.n+=before.size
            else:
                new=local.encode(work,old,protect=self.limits.get("collateral")==0)
                self.metrics.add(before,work,local.decode(new),base=False)
        if new!=old and self.right is None:
            # The common prefix has already been hashed in order.
            self.right=left.copy()
        if self.right is not None:self.right.update(new)
        if self.compress is None:
            if new!=old:_write_spans(self.dest,offset,_xor(old,new))
        else:
            self.dest.write(self.compress.compress(bytes(len(old))if new==old else _xor(old,new)))

    def finish(self,left,slot,initial_energy):
        if self.compress is not None:self.dest.write(self.compress.flush())
        sync_file(self.dest)
        self.dest.close()
        self.metrics.base_energy=initial_energy
        metrics=self.metrics.finish(slot.name,self.limits)
        require(self.right is not None,"Missing changed bytes")
        return dict(xor=hashfile(self.path),bytes=slot.size,before=left.hexdigest(),
                    after=self.right.hexdigest()),metrics


def stage_many(overlay,slot,requests):
    """Read each tile once per group. Every branch gets a physical delta and two hashes.

    A request is (output path, operations, inputs, limits). Keep open file count
    bounded. The caller manages temporary files and publishes only full records.
    """
    from .progress import measure
    require(0<len(requests)<=64,"Use one to 64 lanes per shared pass")
    left=hashlib.sha256()
    energy=0.
    start=offset=0
    with ExitStack()as stack,measure("Preparing weight changes",slot.size)as done:
        lanes=[_Lane(stack,path,slot,ops,inputs,limits) for path,ops,inputs,limits in requests]
        for i,old in enumerate(chunks(overlay,slot.name)):
            local=section(slot,len(old),start)
            before=local.decode(old)
            # Same accumulator, precision and reduction boundaries as Metrics.add.
            source=before.ravel()
            for j in range(0,len(source),262144):
                v=source[j:j+262144].astype(np.float64)
                energy+=float(v@v)
            for lane in lanes:lane.accept(left,local,old,before,i,offset,start)
            left.update(old)
            offset+=len(old)
            start+=before.size
            done(len(old))
        require(start==math.prod(slot.shape) and offset==slot.size,"Incomplete update")
        return [lane.finish(left,slot,energy)for lane in lanes]


def stage(path,overlay,slot,ops,inputs,limits):
    return stage_many(overlay,slot,[(path,ops,inputs,limits)])[0]
