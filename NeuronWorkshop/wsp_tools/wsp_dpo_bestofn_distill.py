"""Distill confirmed preferences into a protected categorical projection.

The fitted objective is one-step direct preference optimization. For a
single categorical choice, log probability differences are differences of
logits, so subtraction of the frozen reference cancels the partition functions.
Use it for a classifier or a next-token decision at a fixed shared prefix.
Sequence-level preferences require an independent sequence trainer.
"""
from __future__ import annotations

import numpy as np

from workshop_core.common import as_int,digest,name_ok,number,require
from workshop_core.edits import numeric
from workshop_core.partition import checked,fitting_keys
from workshop_core.teacher import refine, harvest, save_lessons

__all__=["best_of_n","harvest","save_lessons","pair_rows","train","stage_preferences","stage_npz"]


def best_of_n(panel,propose,*,attempts=6,minimum=2):
    """Grade repeated alternatives independently. Correct rewrites are kept as positives."""
    return refine(panel,propose,rounds=1,attempts=attempts,minimum=minimum)


def pair_rows(teacher,features,*,encode=None):
    """Convert verified preferences into one-step choices on explicit training features.

    Map answers to output rows with encode(answer). An answer that maps to
    another accepted row is never used as a negative. Supply the shared
    predecision feature for each prompt ID.
    """
    require(teacher["type"]=="workshop.teacher.v1","Use confirmed teacher pairs")
    minimum=as_int(teacher["minimum"],"support",2)
    encode=encode or (lambda a:a)
    positives={r["id"]:r for r in teacher["lessons"]}
    pairs=teacher["pairs"]
    data=[]
    used=set()
    for row in pairs:
        key=row["id"]
        require(key in positives and key in features and key not in used,"Missing or duplicate feature group")
        used.add(key)
        source=positives[key]
        require(min(row["support"],row["negative_support"])>=minimum and
                digest(row["input"])==digest(source["input"]),"Unsupported teaching pair")
        ok={as_int(encode(a["answer"]),"output row")for a in source["alternatives"]}
        chosen=as_int(encode(row["chosen"]),"chosen row")
        rejected=as_int(encode(row["rejected"]),"rejected row")
        require(chosen in ok and rejected not in ok,"Overlapping accepted and rejected actions")
        data.append((features[key],chosen,rejected,row["input"]))
    require(data,"No confirmed preferences")
    x,y,z,inputs=zip(*data)
    return dict(features=numeric(x,np.float64),chosen=np.asarray(y),rejected=np.asarray(z),
                inputs=list(inputs),exclude=checked(teacher["exclude"]))


def _rows(d):
    x=numeric(d["features"],np.float64)
    y,z=(np.asarray(d[key])for key in ("chosen","rejected"))
    require(x.ndim==2 and y.shape==z.shape==(len(x),) and
            all(t.dtype.kind in "iu"and t.min()>=0 and t.max()<2**31 for t in (y,z))and
            np.all(y!=z),"Choose distinct output rows for each input")
    return x,y,z


def _margins(x,y,z,d):
    return np.einsum("ij,ij->i",d[y]-d[z],x)


def _measure(margin,beta):
    cost=np.logaddexp(0.,-beta*margin)
    require(np.isfinite(cost).all(),"Invalid preference score")
    return dict(loss=float(cost.mean()),minimum=float(margin.min()),improved=int(np.sum(margin>0)),
                worsened=int(np.sum(margin<0)),equal=int(np.sum(margin==0)))


def train(data,*,anchors=None,beta=.1,steps=64,step=1.,ridge=.001,max_norm=1.,rank=None):
    """Fit a bounded step in the complement of the protected features.

    Return selected output IDs, left and right factors, and a learning report.
    The solver allocates rows for participating actions only. Rank reduction
    is performed before the training and held-out checks.
    """
    x,y,z=_rows(data)
    as_int(steps,"steps",1,10000)
    require(number(beta)>0 and number(step)>0 and number(ridge)>=0 and number(max_norm)>0,
            "Choose a positive temperature scale, learning rate and update limit")
    ids,rev=np.unique(np.concatenate((y,z)),return_inverse=True)
    y,z=rev[:len(x)],rev[len(x):]
    base=x
    protected=0
    if anchors is not None:
        h=numeric(anchors,np.float64)
        require(h.ndim==2 and h.shape[1]==x.shape[1],"Wrong protected feature width")
        _,s,q=np.linalg.svd(h,full_matrices=False)
        q=q[s>np.finfo(float).eps*max(h.shape)*s.max()]
        for _ in range(2):x=x-(x@q.T)@q
        protected=len(q)
    require(np.linalg.norm(x)>np.linalg.norm(base)*np.finfo(float).eps*max(base.shape),
            "Training is blocked by the protected directions")
    delta=np.zeros((len(ids),x.shape[1]),dtype=np.float64)
    def objective(d):
        return np.logaddexp(0.,-beta*_margins(x,y,z,d)).mean()+ridge*.5*np.sum(d*d)
    best=objective(delta)
    rates=[]
    for _ in range(steps):
        logit=beta*_margins(x,y,z,delta)
        gain=(beta/len(x))*np.exp(-np.logaddexp(0.,logit))[:,None]*x
        descent=-ridge*delta
        np.add.at(descent,y,gain)
        np.add.at(descent,z,-gain)
        rate=step
        for _ in range(24):
            proposal=delta+rate*descent
            norm=np.linalg.norm(proposal)
            if norm>max_norm:proposal*=max_norm/norm
            score=objective(proposal)
            if score<best:
                best=score
                delta=proposal
                rates.append(rate)
                break
            rate*=.5
        else:break
    require(rates,"No descent direction from this set of pairs")
    left,s,right=np.linalg.svd(delta,full_matrices=False)
    k=int((s>np.finfo(float).eps*max(delta.shape)*s.max()).sum())
    if rank is not None:k=min(k,as_int(rank,"rank",1))
    require(k>0,"No remaining rank")
    root=np.sqrt(s[:k])
    b=left[:,:k]*root
    a=right[:k]*root[:,None]
    fit=_measure(_margins(base,y,z,b@a),beta)
    require(fit["loss"]<np.log(2.),"Low rank removed the training improvement")
    return ids.tolist(),b,a,dict(rank=k,steps=len(rates),initial=float(np.log(2.)),
                                 train=fit,guard_rank=protected,norm=float(np.linalg.norm(b@a)))


def stage_preferences(project,target,data,validation,*,parent="base",anchors=None,transpose=False,
                      bias=None,max_drift=1.e-5,min_gain=0.,max_worsened=0,limits=None,
                      label="Preference fit",**fit):
    """Validate independent pair outcomes using actual stored logits and limit protected drift."""
    require(type(transpose)is bool and number(max_drift)>=0 and 0<=number(min_gain)<1,"Invalid fit settings")
    as_int(max_worsened,"allowed validation losses")
    x,y,z=_rows(data)
    v,pos,neg=_rows(validation)
    shape=project.model.slot(name_ok(target)).shape
    require(len(shape)==2,"Use a categorical projection matrix")
    n,width=shape[::-1]if transpose else shape
    require(width==v.shape[1]==x.shape[1] and all(int(q.max())<n for q in (y,z,pos,neg)),
            "Projection shape and preference pairs disagree")
    h=None if anchors is None else numeric(anchors,np.float64)
    train_keys=sorted(set(checked(data.get("exclude",[])))|set(fitting_keys(x,h,data.get("inputs"))))
    val=fitting_keys(v,None,validation.get("inputs"))
    require(not set(val).intersection(train_keys),"Preference validation overlaps training data")
    require(len(fitting_keys(v))==len(v),"Repeated validation features")
    if validation.get("inputs")is not None:
        from workshop_core.partition import training_keys
        source=validation["inputs"]
        require(len(training_keys(source.tolist()if hasattr(source,"tolist")else source))==len(v),
                "Repeated validation inputs")
    ids,b,a,info=train(data,anchors=h,**fit)
    full=np.zeros((n,a.shape[0]),np.float64)
    full[ids]=b
    op=dict(op="low_rank",target=target,B=full,A=a,transpose=transpose)
    idx=sorted(set(ids)|set(map(int,pos))|set(map(int,neg)))
    offset=np.zeros(len(idx))
    if bias is not None:
        fixed=project.read(name_ok(bias),parent)
        require(fixed.shape==(n,),"Check the frozen bias shape")
        offset=fixed[idx].astype(float)
    ci,ri=np.searchsorted(idx,pos),np.searchsorted(idx,neg)
    stored={}
    def verify(view):
        old,new=view.rows(target,idx,transpose=transpose)
        # Only the selected output rows should change. Check the remaining
        # coordinates through collateral=0 in the low-rank write policy.
        margin=_margins(v,ci,ri,old)+offset[ci]-offset[ri]
        shift=_margins(v,ci,ri,new-old)
        now=margin+shift
        score=_measure(shift,fit.get("beta",.1))
        acquired=np.flatnonzero((margin<=0)&(now>0)).tolist()
        lost=np.flatnonzero((margin>0)&(now<=0)).tolist()
        drift=0. if h is None else float(np.abs(h@(new-old).T).max())
        require(not lost and drift<=max_drift,"A prior choice or protected response was lost")
        require(score["worsened"]<=max_worsened and score["loss"]<info["initial"]*(1-min_gain),
                "Validation preferences did not improve within limits after rounding")
        stored.update(validation=score,gained=acquired,lost=lost,protected_max_abs=drift,metrics=view.metrics(target))
        return True
    controls={"collateral":0,**(limits or {})}
    require(controls["collateral"]==0,"Unselected output rows must stay fixed")
    rev=project.stage(dict(edits=[op],limits=controls,label=label,exclude=train_keys,validation=val),
                      parent=parent,validate=verify)
    return dict(revision=rev,fit=info,stored=stored,rows=ids)


def stage_npz(project,target,batch,**options):
    """Read features, chosen, rejected and corresponding _val arrays from a portable NPZ."""
    from workshop_core.common import keys
    with np.load(batch,allow_pickle=False)as data:
        raw={k:data[k]for k in data.files}
        require(len(raw)==len(data.files),"Duplicate column")
    keys(raw,["features","chosen","rejected","features_val","chosen_val","rejected_val"],
         ["anchors","inputs","inputs_val","exclude"])
    h=raw.pop("anchors",None)
    a={k:v for k,v in raw.items()if not k.endswith("_val")}
    if "exclude"in a:a["exclude"]=a["exclude"].tolist()
    b={k[:-4]:v for k,v in raw.items()if k.endswith("_val")}
    return stage_preferences(project,target,a,b,anchors=h,**options)
