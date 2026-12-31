"""Shape-checked, framework-independent edit recipes.

A recipe can refer to numeric weights in separate files. Staging captures the
resulting physical bytes. Applying a revision later needs no donor or adapter.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .common import (WorkshopError, as_int, hashfile, inside, keys, name_ok, number,
                     require, check_digest, digest)
from .formats import open_model


def numeric(data, kind=None):
    val=np.asarray(data)
    require(val.dtype.kind in "fiu" and val.size and np.isfinite(val).all(),
            "Expected non-empty finite numerical data")
    if kind is not None:
        val=val.astype(kind,copy=False)
        require(np.isfinite(val).all(),"Numerical conversion overflow")
    return val


def selection(shape, spec):
    """Only basic positive-step slices. No duplicate or silently clipped indices."""
    if spec is None:
        return (...,)
    require(isinstance(spec,list) and len(spec)==len(shape),"A slice needs one index per axis")
    parts=[]
    for width,sub in zip(shape,spec):
        if sub is None:
            parts.append(slice(None))
        elif type(sub)is int:
            parts.append(as_int(sub,"index",maximum=width-1))
        else:
            require(isinstance(sub,list) and len(sub) in (2,3),"Expected [start, stop, optional step]")
            start,stop=as_int(sub[0],"start"),as_int(sub[1],"stop",maximum=width)
            require(start<stop,"Empty range")
            parts.append(slice(start,stop,as_int(sub[2],"step",minimum=1) if len(sub)==3 else 1))
    return tuple(parts)


class Inputs:
    def __init__(self,base_dir,*,trusted=False):
        self.root=Path(base_dir).resolve(strict=True)
        self.trusted=trusted
        self.cache={}
        self.snapshots={}
        self.pins={}

    def read(self,source,dtype):
        if not isinstance(source,dict):
            return numeric(source,dtype)
        keys(source,["file"],["key","slice","transpose","sha256"],label="tensor source")
        path=inside(self.root,source["file"])
        if path not in self.cache:
            if path.suffix.lower()==".npy":
                self.cache[path]=None
                self.snapshots[path]=hashfile(path)
            else:
                model=open_model(path,trusted=self.trusted)
                self.cache[path]=model
                self.snapshots[path]=digest(model.snapshot())
        if "sha256"in source:
            if path not in self.pins:self.pins[path]=hashfile(path)
            require(check_digest(source["sha256"])==self.pins[path],"Source file checksum changed")
        model=self.cache[path]
        if model is None:
            require("key" not in source,"Do not give a key for NPY files")
            value=np.load(path,allow_pickle=False,mmap_mode="r")
        else:
            require("key"in source,"Expected a source tensor key")
            value=model.read(name_ok(source["key"]))
        value=value[selection(value.shape,source.get("slice"))]
        require(type(source.get("transpose",False)) is bool, "transpose must be boolean")
        if source.get("transpose"):
            require(value.ndim==2,"Only a matrix may be transposed")
            value=value.T
        return numeric(value,dtype)

    def verify(self):
        for p,m in self.cache.items():
            value=hashfile(p) if m is None else digest(m.snapshot())
            require(value==self.snapshots[p],"A recipe input changed during staging")


def shape_as(value,shape):
    require(value.shape==shape, f"Expected shape {shape}, got {value.shape}. No implicit broadcasting.")
    return value


def _indices(values,width):
    require(isinstance(values,list) and values,"Expected a nonempty list of indices")
    result=[as_int(x,"position",maximum=width-1) for x in values]
    require(len(set(result))==len(result),"Repeated positions")
    return result


def execute(work,op,inputs):
    """Operations are ordered. All operations on one tensor share one accumulator."""
    kind=op.get("op")
    if kind=="fold":
        from .fold import compile_kernel
        compile_kernel(work.shape,work.dtype,op,inputs).apply(work)
        return
    rules={
        "set":(["value"],["broadcast"]), "add":(["value"],["scale","broadcast"]),
        "scale":(["scale"],[]), "blend":(["value","scale"],[]),
        "task":(["value","reference"],["scale"]),
        "low_rank":(["B","A"],["scale","alpha","transpose"]),
        "scatter":(["indices","value"],["mode","scale"]),
        "channels":(["axis","indices","value"],["scale","sources"]),
        "rotate":(["axis","indices","radians"],[]),
        "clamp":(["lower","upper"],[]),
        "project_out":(["basis"],["scale","axis"]),
    }
    require(kind in rules,f"Unknown operation {kind!r}")
    needed,options=rules[kind]
    keys(op,["op","target",*needed],["slice","label",*options],label="edit")
    if "label" in op:
        name_ok(op["label"])
    sl=selection(work.shape,op.get("slice"))
    value=work[sl]
    scale=number(op.get("scale",1.0),"scale")
    read=lambda key:inputs.read(op[key],work.dtype)
    def match(key):
        data=read(key)
        broadcast=op.get("broadcast",False)
        require(type(broadcast)is bool,"broadcast must be boolean")
        if broadcast:
            require(data.ndim==0,"Only explicit scalar broadcast is supported")
            return np.broadcast_to(data,value.shape)
        return shape_as(data,value.shape)
    with np.errstate(over="raise", invalid="raise",divide="raise"):
        if kind=="set":
            result=match("value")
        elif kind=="add":
            result=value+match("value")*scale
        elif kind=="scale":
            result=value*scale
        elif kind=="task":
            result=value+(match("value")-match("reference"))*scale
        elif kind=="blend":
            result=value+(match("value")-value)*scale
        elif kind=="low_rank":
            b,a=read("B"),read("A")
            require(a.ndim==2 and b.ndim==2 and a.shape[0]==b.shape[1]>0,"Low-rank factor mismatch")
            require(type(op.get("transpose",False)) is bool,"transpose must be boolean")
            if "alpha" in op:
                scale*=number(op["alpha"],"alpha")/a.shape[0]
            target=value.T if op.get("transpose") else value
            require(target.shape==(b.shape[0],a.shape[1]),"Update does not fit this projection")
            # Block the row product. No dense B@A matrix is retained.
            rows=max(1,(4<<20)//(work.dtype.itemsize*target.shape[1]))
            for i in range(0,len(target),rows):
                target[i:i+rows]+=(b[i:i+rows]@a)*scale
            result=value
        elif kind=="scatter":
            coords=op["indices"]
            require(value.ndim and isinstance(coords,list) and coords,"Expected coordinate list")
            seen=set()
            for group in coords:
                require(isinstance(group,list) and len(group)==value.ndim,"Coordinate rank mismatch")
                point=tuple(as_int(c,"index",maximum=d-1)for c,d in zip(group,value.shape))
                require(point not in seen,"Ambiguous duplicate coordinate")
                seen.add(point)
            idx=tuple(np.asarray(coords,dtype=np.intp).T)
            changes=shape_as(read("value"),(len(coords),))
            mode=op.get("mode","add")
            require(mode in ("set","add") and (mode=="add" or "scale" not in op),"Invalid scatter mode")
            result=value
            result[idx]=changes if mode=="set" else result[idx]+changes*scale
        elif kind in ("channels","rotate"):
            axis=as_int(op["axis"],"axis",maximum=value.ndim-1)
            dst=np.moveaxis(value,axis,0)
            ids=_indices(op["indices"],len(dst))
            if kind=="channels":
                donor=read("value")
                require(donor.ndim==value.ndim,"Channel rank mismatch")
                donor=np.moveaxis(donor,axis,0)
                if "sources" in op:
                    donor=donor[_indices(op["sources"],len(donor))]
                dst[ids]+=scale*(shape_as(donor,dst[ids].shape)-dst[ids])
            else:
                require(len(ids)==2,"Rotations need two axes")
                rad=number(op["radians"])
                x,y=dst[ids]
                dst[ids]=np.stack([np.cos(rad)*x-np.sin(rad)*y,np.sin(rad)*x+np.cos(rad)*y])
            result=value
        elif kind=="clamp":
            lo,hi=number(op["lower"]),number(op["upper"])
            require(lo<hi,"Empty clamp range")
            result=np.clip(value,lo,hi)
        elif kind=="project_out":
            axis=as_int(op.get("axis",0),"axis",maximum=value.ndim-1)
            dst=np.moveaxis(value,axis,0)
            basis=read("basis")
            require(basis.ndim==2 and basis.shape[0]==len(dst),"Expected [axis width, directions]")
            u,s,_=np.linalg.svd(basis,full_matrices=False)
            rank=int((s > np.finfo(s.dtype).eps*max(basis.shape)*s[0]).sum())
            require(0<rank<len(dst),"Empty or full-span projection")
            u=u[:,:rank]
            flat=dst.reshape(len(dst),-1)
            dst[...]=(flat-scale*u@(u.T@flat)).reshape(dst.shape)
            result=value
        else:
            raise WorkshopError("Unknown operation")
        require(np.isfinite(result).all(), "Nonfinite edit")
        work[sl]=result


class Metrics:
    """Accumulate before, requested and physically stored changes without retaining tensors."""
    def __init__(self):
        self.changed=self.collateral=self.erased=self.intended=self.n=0
        self.max_abs=self.rounding=self.energy=self.base_energy=0.

    def add(self,before,desired,stored,*,base=True):
        a,b,c=(x.reshape(-1) for x in (before,desired,stored))
        self.n+=a.size
        for i in range(0,a.size,262144):
            old,want,new=(v[i:i+262144].astype(np.float64) for v in (a,b,c))
            mask=old!=new
            change=new-old
            self.changed+=int(mask.sum())
            self.intended+=int((old!=want).sum())
            self.collateral+=int((mask&(old==want)).sum())
            self.erased+=int((~mask&(old!=want)).sum())
            self.max_abs=max(self.max_abs,float(np.abs(change).max()))
            self.rounding=max(self.rounding,float(np.abs(new-want).max()))
            self.energy+=float(change@change)
            if base:self.base_energy+=float(old@old)
        return self

    def finish(self,name,limits):
        require(self.n and np.isfinite([self.max_abs,self.rounding,self.energy,self.base_energy]).all(),
                "Metrics overflowed or no samples")
        metrics=dict(elements=int(self.n),changed=self.changed,intended=self.intended,
                     collateral=self.collateral,erased=self.erased,max_abs=self.max_abs,
                     max_rounding=self.rounding,rms=(self.energy/self.n)**0.5,
                     relative_norm=(self.energy/self.base_energy)**0.5 if self.base_energy else None)
        require(self.changed>self.collateral,
                f"No numerical change survived in {name}. Check the scale and storage precision.")
        for key,cap in limits.items():
            require(metrics[key] is not None and metrics[key]<=cap, f"Exceeded {key} limit on {name}")
        return metrics


def edit_tensor(slot,original,ops,inputs,limits):
    before=slot.decode(original)
    work=before.astype(np.float64 if slot.kind=="F64" else np.float32,copy=True)
    for op in ops:
        execute(work,op,inputs)
    packed=slot.encode(work,original,protect=limits.get("collateral")==0)
    return packed,Metrics().add(before,work,slot.decode(packed)).finish(slot.name,limits)


def verify_binding(project,parent,recipe):
    """An optional preparation receipt keeps plans tied to the original checkpoint."""
    if "binding" not in recipe:return
    spec=recipe["binding"]
    if isinstance(spec,dict)and spec.get("type")=="workshop.pocket.base.v1":
        from .pocket import check_binding
        return check_binding(project,parent,spec)
    keys(spec,["base","parent","weights"])
    require(spec["base"]==project.base_id and spec["parent"]==parent and
            spec["weights"]==project.logical_id(parent),"This plan was prepared on another checkpoint")


def edits_by_tensor(recipe):
    keys(recipe,["edits"],["version","limits","label","exclude","validation","binding"],label="recipe")
    require(type(recipe.get("version",1)) is int and recipe.get("version",1)==1, "Unsupported recipe version")
    name_ok(recipe.get("label","experiment"),"label")
    limits=recipe.get("limits",{})
    keys(limits,[],["collateral","erased","max_abs","max_rounding","rms","relative_norm","changed"],
         label="limits")
    require(all(number(v)>=0 for v in limits.values()),"Negative limit")
    ops=recipe["edits"]
    require(isinstance(ops,list) and ops, "Provide at least one edit")
    by_name={}
    for op in ops:
        require(isinstance(op,dict),"Expected a list of operations")
        by_name.setdefault(name_ok(op.get("target"),"tensor name"),[]).append(op)
    return by_name
