"""Inspect actual stored values, density, rounding and change locations without loading a graph."""
from __future__ import annotations

import math
import numpy as np

from .common import as_int,require
from .streaming import section


def inspect_tensor(project,name,revision="base",*,against=None,grid=24,top=8):
    """Count nonzero values and channel occupancy exactly. Bin a flattened matrix into a small map.

    Rows are the first axis, columns the remaining axes. A zero coefficient
    by itself does not imply an inactive neuron. Run probes through the model
    before diagnosing inactivity.
    """
    as_int(grid,"grid resolution",1,128)
    as_int(top,"outlier count",0,1024)
    slot=project.model.slot(name)
    total=math.prod(slot.shape)
    height=slot.shape[0]if len(slot.shape)>1 else 1
    width=total//height
    rows,cols=min(grid,height),min(grid,width)
    n=rows*cols
    sums=np.zeros((6,n),np.float64)
    occupied_rows=np.zeros(height,bool)if height<=4_194_304 else None
    occupied_cols=np.zeros(width,bool)if width<=4_194_304 else None
    position=0
    nonzero=changed=lost=added=0
    biggest=[]
    start=math.inf
    end=-math.inf
    view=project.overlay(revision)
    if against is None or against==revision:
        blocks=((b,b)for b in view.blocks(name))
    else:
        blocks=zip(view.blocks(name),project.overlay(against).blocks(name),strict=True)
    for new,old in blocks:
        s=section(slot,len(new),position)
        a=s.decode(new).ravel().astype(float)
        b=s.decode(old).ravel().astype(float)if new is not old else a
        active=a!=0
        swaps=a!=b
        change=a-b
        start=min(start,float(a.min()))
        end=max(end,float(a.max()))
        nonzero+=int(active.sum())
        changed+=int(swaps.sum())
        lost+=int(np.count_nonzero((b!=0)&~active))
        added+=int(np.count_nonzero(active&(b==0)))
        index=np.arange(position,position+a.size,dtype=np.int64)
        y,x=np.divmod(index,width)
        if occupied_rows is not None:
            occupied_rows[y[active]]=True
        if occupied_cols is not None:
            occupied_cols[x[active]]=True
        bins=(y*rows//height)*cols+x*cols//width
        with np.errstate(over="raise",invalid="raise"):
            for i,t in enumerate((None,a,a*a,active,change*change,swaps)):
                sums[i]+=np.bincount(bins,weights=t,minlength=n)
        if top:
            metric=np.abs(change if against is not None else a)
            k=min(top,a.size)
            indices=np.argpartition(-metric,k-1)[:k]
            for j in indices:
                if not metric[j]:continue
                biggest.append((float(metric[j]),int(index[j]),float(b[j]),float(a[j])))
            biggest=sorted(biggest,key=lambda x:(-x[0],x[1]))[:top]
        position+=a.size
    require(position==total and np.isfinite(sums).all() and (sums[0]>0).all(),"Invalid measurement")
    def table(v):
        return v.reshape(rows,cols).tolist()
    def occupancy(lines):
        if lines is None:return None
        empty=np.flatnonzero(~lines)
        return dict(total=len(lines),all_zero=len(empty),first_zero=empty[:top].tolist())
    return dict(name=name,revision=revision,against=against,shape=list(slot.shape),storage=slot.kind,
                matrix=[height,width],elements=total,nonzero=nonzero,density=nonzero/total,
                minimum=start,maximum=end,mean=float(sums[1].sum()/total),
                rms=float(np.sqrt(sums[2].sum()/total)),
                rows=occupancy(occupied_rows),columns=occupancy(occupied_cols),
                changed=changed,became_zero=lost,became_nonzero=added,
                change_rms=float(np.sqrt(sums[4].sum()/total)),
                peaks=[dict(index=list(map(int,np.unravel_index(i,slot.shape))),
                            value=y,before=x,abs_magnitude=m)for m,i,x,y in biggest],
                grid=dict(mean=table(sums[1]/sums[0]),rms=table(np.sqrt(sums[2]/sums[0])),
                          density=table(sums[3]/sums[0]),change_rms=table(np.sqrt(sums[4]/sums[0])),
                          changed=table(sums[5].astype(np.int64))))


def survey(project,revision="base",*,against=None,match="",top=8):
    """Read selected numeric weights. Skip explicitly locked parameters with a reason."""
    project.verify_base()
    rows=[]
    locked=[]
    for name,s in project.model.slots.items():
        if match not in name:continue
        if not s.editable:
            locked.append(dict(name=name,reason=s.locked or s.kind))
            continue
        row=inspect_tensor(project,name,revision,against=against,grid=1,top=top)
        del row["grid"]
        rows.append(row)
    require(rows or locked,"No matching tensors")
    project.verify_base()
    return dict(base=project.base_id,revision=revision,against=against,weights=rows,skipped=locked,
                total=sum(r["elements"]for r in rows),changed=sum(r["changed"]for r in rows),
                became_zero=sum(r["became_zero"]for r in rows))
