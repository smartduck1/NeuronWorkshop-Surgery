"""Merge named task directions across formats, preserving a frozen host and optional protected responses.

Each source is a model relative to its own reference. The default reference
is the original host, even if the edit is applied to a later parent. The
caller is responsible for matching feature coordinates across models.
For unaligned features use a fitted graft or paired signal search first.
"""
from __future__ import annotations
from pathlib import Path
import tempfile

import numpy as np

from .common import (as_int,digest,hashfile,inside,is_link,keys,load,name_ok,number,
                     relative,require)
from .edits import Inputs,numeric
from .formats import open_model
from .partition import training_keys,checked


def _trim(array,density,rescale=False):
    if density==1:return array
    n=max(1,int(array.size*density))
    top=np.abs(array).ravel()
    cutoff=np.partition(top,len(top)-n)[len(top)-n]
    keep=top>cutoff
    if cutoff>0:
        keep[np.flatnonzero(top==cutoff)[:n-int(keep.sum())]]=True
    out=np.where(keep.reshape(array.shape),array,0.)
    if rescale:
        size=np.abs(out).sum()
        if size:out*=min(float(np.sum(top)/size),1.35)
    return out


def directions(deltas,weights,*,method="mean",density=1.,fraction=1.,equalize=.25):
    """Return a combined task vector and signed conflicts before filtering.

    mean divides by the sum of absolute weights. sum preserves scale.
    ties admits only agreeing coordinates. della is deterministic ranked
    pruning with a bounded L1 rescale. tsv and isoc require matrices.
    """
    moved=[numeric(d,np.float64)for d in deltas]
    w=[number(x) for x in weights]
    require(len(moved)==len(w)>0 and all(w)and all(d.shape==moved[0].shape for d in moved),
            "Choose matched directions with finite, nonzero weights")
    require(method in ("mean","sum","ties","della","tsv","isoc"),"Unknown merge policy")
    require(0<number(density)<=1 and 0<number(fraction)<=1 and 0<=number(equalize)<=1,
            "Check density, fraction and equalization")
    require((method in ("tsv","isoc")or fraction==1)and (method=="isoc"or equalize==.25),
            "Rank fraction and equalization only affect spectral merges")
    shape=moved[0].shape
    plus=np.zeros(shape,bool)
    minus=plus.copy()
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        for j,(v,alpha) in enumerate(zip(moved,w)):
            pos,neg=(v>0,v<0)if alpha>0 else(v<0,v>0)
            plus|=pos
            minus|=neg
            moved[j]=_trim(v,density,rescale=method=="della")*alpha
        total=np.asarray(sum(moved))
        if method=="mean":total/=sum(map(abs,w))
        elif method=="ties":
            vote=np.sign(total)
            votes=np.zeros(shape)
            total.fill(0.)
            for d,alpha in zip(moved,w):
                keep=(np.sign(d)==vote)&(d!=0)
                total+=np.where(keep,d,0.)
                votes+=np.where(keep,abs(alpha),0.)
            total/=np.where(votes==0,1.,votes)
        elif method in ("tsv","isoc"):
            require(len(shape)==2,"Select matrix targets for spectral merges")
            svd=lambda x:np.linalg.svd(x,full_matrices=False)
            k=max(1,int(fraction*min(shape)))
            if method=="isoc":
                l,s,r=svd(total)
                s=s[:k]
                t=(1-equalize)*s+equalize*s.mean()
                norm=np.linalg.norm(t)
                if norm:total=(l[:,:k]*(t*(np.linalg.norm(s)/norm)))@r[:k]
            else:
                keep=max(1,k//len(w))
                require(len(w)<=min(shape),"Not enough dimensions for a distinct direction per source")
                pieces=[]
                for d in moved:
                    l,s,r=svd(d)
                    rank=min(keep,int((s>max(shape)*np.finfo(float).eps*s.max()).sum()))
                    if rank:pieces.append((l[:,:rank],s[:rank],r[:rank]))
                if pieces:
                    u,_,vh=svd(np.concatenate([p[0]for p in pieces],axis=1))
                    v,_,wh=svd(np.concatenate([p[2]for p in pieces],axis=0))
                    total=((u@vh)*np.concatenate([p[1]for p in pieces]))@(v@wh)
        require(np.isfinite(total).all(),"Merge overflow")
    return total,dict(active=int(np.count_nonzero(plus|minus)),conflicts=int(np.count_nonzero(plus&minus)),
                      retained=int(np.count_nonzero(total)),norm=float(np.linalg.norm(total)))


def _model(root,name,trusted):
    parent=inside(root,relative(name),file=False)
    require(parent.exists() and not is_link(parent),f"Missing or linked input model {name!r}. Check the path relative to inputs.")
    return open_model(parent,trusted=trusted)


def stage_merge(project,plan,*,parent="base",source_dir=None,trusted=False,temp_dir=None):
    """Stage multiple named tensors together, checking protected directions after storage.

    A plan has sources with model, weight, optional reference, optional names
    mapping host keys to source keys and optional transpose list. targets is
    an explicit list. guards maps a target to protected matrix input rows.
    Files are relative to the plan. Peak workspace includes the directions
    for the largest selected tensor and one temporary file per changed tensor.
    """
    if isinstance(plan,(str,Path)):
        file=Path(plan).resolve(strict=True)
        if source_dir is None:source_dir=file.parent
        plan=load(file)
    keys(plan,["sources","targets"],["guards","max_drift","method","density","fraction","equalize",
               "scale","limits","label","exclude"],label="merge")
    root=Path(source_dir or Path.cwd()).resolve(strict=True)
    slots=plan["targets"]
    require(type(slots)is list and slots and all(name_ok(k)for k in slots)
            and len(set(slots))==len(slots),"Choose distinct target tensors")
    require(type(plan["sources"])is list and 1<=len(plan["sources"])<=128,"Choose 1 to 128 sources")
    scale=number(plan.get("scale",1.))
    require(scale!=0,"Use a nonzero gain")
    inputs=Inputs(root,trusted=trusted)
    guards=plan.get("guards",{})
    require(type(guards)is dict and set(guards)<=set(slots),"Guard each selected target by name")
    tolerance=number(plan.get("max_drift",1.e-5))
    require(tolerance>=0,"Negative drift budget")
    controls={}
    exclude=set(checked(plan.get("exclude",[])))
    for name,spec in guards.items():
        t=inputs.read(spec,np.float64)
        s=project.model.slot(name).shape
        require(len(s)==2 and t.ndim==2 and t.shape[1]==s[1],"Guard width must match input columns")
        controls[name]=t
        exclude.update(training_keys(t.tolist()))
    snapshots=[]
    loaded={}
    def read(key):
        if key not in loaded:
            source=_model(root,key,trusted)
            tag=digest(source.snapshot())
            snapshots.append((source,tag))
            loaded[key]=(source,tag)
        return loaded[key]
    items=[]
    seen=set()
    src_info=[]
    for d in plan["sources"]:
        keys(d,["model","weight"],["reference","names","transpose","reference_names","sha256"])
        src,sid=read(d["model"])
        require(d.get("sha256",sid)==sid,"Donor model identity changed")
        ref,rid=read(d["reference"])if "reference"in d else(project.model,project.base_id)
        names=d.get("names",{})
        refs=d.get("reference_names",names if "reference"in d else {})
        flip=d.get("transpose",[])
        require(all(type(v)is dict and set(v)<=set(slots)and all(name_ok(k)for k in v.values())
                    for v in (names,refs))and type(flip)is list and set(flip)<=set(slots)
                    and len(flip)==len(set(flip)),"Invalid name or orientation mapping")
        weight=number(d["weight"])
        key=digest([sid,rid,names,refs,sorted(flip)])
        require(key not in seen,"Repeated donor direction. Adjust its weight instead.")
        seen.add(key)
        items.append((src,ref,names,refs,set(flip),weight,"reference"in d))
        src_info.append(dict(source=sid,reference=rid,weight=weight,mapping=key))
    recipe=dict(label=plan.get("label","Task merge"),edits=[],limits=plan.get("limits",{"collateral":0}),
                exclude=sorted(exclude))
    details={}
    with tempfile.TemporaryDirectory(dir=temp_dir,prefix="nw-merge-")as tmp:
        for j,name in enumerate(slots):
            shape=project.model.slot(name).shape
            def direction(item):
                src,ref,names,refs,flip,_,external=item
                a=src.read(names.get(name,name)).astype(float)
                b=ref.read(refs.get(name,name)).astype(float)
                if name in flip:
                    require(a.ndim==2,"Transpose only a matrix")
                    a=a.T
                    if external:b=b.T
                require(a.shape==b.shape==shape,f"Direction does not match {name}")
                return a-b
            opts={k:plan[k]for k in ("method","density","fraction","equalize")if k in plan}
            moved,info=directions(map(direction,items),[i[5]for i in items],**opts)
            moved*=scale
            if name in controls:
                h=controls[name]
                _,s,q=np.linalg.svd(h,full_matrices=False)
                q=q[s>np.finfo(float).eps*max(h.shape)*s.max()]
                for _ in range(2):moved-=(moved@q.T)@q
                info["protected_rank"]=len(q)
            info["applied_norm"]=float(np.linalg.norm(moved))
            details[name]=info
            if not np.any(moved):continue
            path=Path(tmp)/f"{j}.npy"
            np.save(path,moved,allow_pickle=False)
            recipe["edits"].append(dict(op="add",target=name,value=dict(file=path.name,sha256=hashfile(path))))
            del moved
        require(recipe["edits"],"No supported direction after merging")
        def validate(view):
            for name in view.names:
                if name in controls:
                    drift=float(np.abs(view.response(name,controls[name])).max())
                    require(drift<=tolerance,"Protected responses shifted after rounding")
                    details[name]["stored_drift"]=drift
                details[name]["stored"]=view.metrics(name)
            inputs.verify()
            for source,sid in snapshots:
                require(digest(source.snapshot())==sid,"Donor changed during merge")
            return True
        revision=project.stage(recipe,parent=parent,source_dir=tmp,validate=validate)
    return dict(revision=revision,sources=src_info,targets=details,method=plan.get("method","mean"))


def stage_bias(project,target,deltas,*,parent="base",limits=None,label="Bias shift"):
    """Edit named logits by index on any editable vector. Report the stored changes."""
    shape=project.model.slot(name_ok(target)).shape
    require(len(shape)==1,"Select a bias vector")
    if isinstance(deltas,str):deltas=parse_bias_edits(deltas)
    require(type(deltas)is dict and deltas,"Provide index to delta pairs")
    indices=[as_int(i,"bias index",0,shape[0]-1)for i in deltas]
    values=[number(deltas[i]) for i in indices]
    require(all(values),"Skip zero changes")
    op=dict(op="scatter",target=target,indices=[[i]for i in indices],value=values)
    stored=[]
    def validate(view):
        a,b=view.read(target,prior=True),view.read(target)
        for idx,d in zip(indices,values):
            before,after=float(a[idx]),float(b[idx])
            require((after-before)*d>0,"A requested bias change vanished or reversed in storage")
            stored.append(dict(index=idx,before=before,after=after,requested=d))
        return True
    rev=project.stage(dict(edits=[op],label=label,limits={"collateral":0}if limits is None else limits),
                      parent=parent,validate=validate)
    return dict(revision=rev,target=target,stored=stored)


def parse_bias_edits(spec):
    """Parse an index:delta list without silently replacing duplicate entries."""
    edits={}
    for item in spec.split(","):
        tid,delta=item.split(":")
        i=as_int(int(tid),"bias index")
        require(i not in edits,"Duplicate bias index")
        edits[i]=number(float(delta))
    return edits
