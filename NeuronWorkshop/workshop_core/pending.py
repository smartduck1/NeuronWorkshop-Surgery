"""Validate a proposed change on its rounded storage before committing a revision.

Pass a trusted function to project.stage(recipe, validate=...). The function
receives one temporary view. It must return True. A failed guard leaves no
new revision. Guards are local checks and do not replace an independent test.
"""
from __future__ import annotations
import math

import numpy as np
from .common import canonical,loads,require
from .edits import numeric
from . import streaming


class _Provisional:
    def __init__(self,ledger,scratch):
        self.parent=ledger
        self.temp=scratch

    def payload(self,rev,index):
        if rev is None:return self.temp/f"{index}.xor"
        return self.parent.payload(rev,index)


class Pending:
    """A precommit view of parent and proposed tensors, valid during the callback."""
    def __init__(self,project,parent,record,scratch):
        from .history import _Overlay
        self._before=project.overlay(parent)
        self._after=_Overlay(_Provisional(project.ledger,scratch),project.model,
                             [*project.ledger.path(parent),(None,record)])
        self._names=tuple(change["name"] for change in record["changes"])
        self.parent=parent
        self._metrics=loads(canonical({c["name"]:c["metrics"]for c in record["changes"]}))

    @property
    def names(self):
        return self._names

    def metrics(self,name):
        """Physical rounding, count and norm information for a proposed edit."""
        return loads(canonical(self._metrics[name]))

    def read(self,name,*,prior=False):
        """Decode one tensor as a private array. No mutation can affect the pending change."""
        require(self._after is not None,"Expired proposal")
        view=self._before if prior else self._after
        return view.model.slot(name).decode(view.resolve(name)).copy()

    def tiles(self,name):
        """Yield linear start, old and revised arrays, aligned to the storage encoding."""
        require(self._after is not None,"Expired proposal")
        slot=self._after.model.slot(name)
        i=0
        for a,b in zip(self._before.blocks(name),self._after.blocks(name),strict=True):
            s=streaming.section(slot,len(a),i)
            yield i,s.decode(a),s.decode(b)
            i+=math.prod(s.shape)

    def rows(self,name,indices,*,transpose=False):
        """Return selected linear output rows before and after writing, without decoding the full matrix."""
        from .common import as_int
        require(self._after is not None,"Expired proposal")
        shape=self._after.model.slot(name).shape
        require(len(shape)==2 and type(transpose)is bool,"Select a matrix")
        count,width=shape[::-1]if transpose else shape
        keys=[as_int(k,"output row",0,count-1)for k in indices]
        require(keys and len(set(keys))==len(keys),"Choose distinct output rows")
        # Sorted physical coordinates allow odd widths that cross tile boundaries.
        ix=np.asarray(keys,dtype=np.int64)
        offsets=(np.arange(width)[None,:]*count+ix[:,None]if transpose else
                 ix[:,None]*width+np.arange(width)[None,:]).ravel()
        order=np.argsort(offsets)
        positions=offsets[order]
        previous=np.empty(len(order),np.float64)
        current=np.empty_like(previous)
        done=0
        for start,a,b in self.tiles(name):
            end=int(positions.searchsorted(start+a.size))
            into=order[done:end]
            where=positions[done:end]-start
            previous[into]=a.ravel()[where]
            current[into]=b.ravel()[where]
            done=end
        require(done==len(order),"Short matrix read")
        return previous.reshape(len(keys),width),current.reshape(len(keys),width)

    def response(self,name,features,*,transpose=False):
        """Measure X @ (W_new - W_parent).T in rows. Transpose for stored input-by-output matrices."""
        require(self._after is not None,"Expired proposal")
        x=numeric(features,np.float64)
        slot=self._after.model.slot(name)
        require(type(transpose)is bool and len(slot.shape)==2 and x.ndim==2,"Expected two matrices")
        rows,cols=slot.shape
        require(x.shape[1]==(rows if transpose else cols),"Check feature width and orientation")
        out=np.zeros((len(x),cols if transpose else rows),np.float64)
        if cols>streaming.ELEMENTS:
            # Pads and partial rows require explicit slicing when a row spans several tiles.
            for start,left,right in self.tiles(name):
                part=(right.astype(float)-left).ravel()
                while len(part):
                    r,c=divmod(start,cols)
                    n=min(cols-c,len(part))
                    if transpose:
                        out[:,c:c+n]+=x[:,r:r+1]*part[:n]
                    else:
                        out[:,r]+=x[:,c:c+n]@part[:n]
                    start+=n
                    part=part[n:]
        else:
            for start,left,right in self.tiles(name):
                delta=(right.astype(float)-left).reshape(-1,cols)
                i=start//cols
                if transpose:out+=x[:,i:i+len(delta)]@delta
                else:out[:,i:i+len(delta)]=x@delta.T
        require(np.isfinite(out).all(),"Nonfinite output movement")
        return out

    def _close(self):
        self._after=self._before=None


def approve(project,parent,record,scratch,validate):
    require(callable(validate),"Provide a local validation function")
    view=Pending(project,parent,record,scratch)
    try:
        require(validate(view)is True,"Pending change did not pass the storage guard")
    finally:
        view._close()
    project.verify_base()
