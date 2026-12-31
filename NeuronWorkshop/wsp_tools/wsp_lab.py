"""Fit a protected low-rank edit to activation pairs, then measure stored results.

Use a mapping or NPZ/SafeTensors file with X, Y_delta, X_val, Y_val and
protect. Rows are examples. Targets are changes in the linear layer output.
Optional weights apply to fitting only. Optional inputs and inputs_val hold
the original inputs to exclude from a later final panel. Use separate source
groups even for rows with different feature vectors.
"""
from __future__ import annotations

from pathlib import Path
import html
import numpy as np

from workshop_core.common import (as_int,digest,hashfile,json_new,keys,
                                  name_ok,number,pretty,publish_dir,require,write_new)
from workshop_core.edits import numeric
from workshop_core.formats import open_model
from workshop_core.partition import fitting_keys


def paths(root,selection):
    """Resolve an explicit name to file mapping within a chosen directory."""
    from workshop_core.common import inside
    require(type(selection)is dict and selection,"List the requested input paths")
    return {name_ok(k):inside(root,v) for k,v in selection.items()}


def dump(path,data):
    """Write a new JSON record. Existing runs remain unchanged."""
    json_new(path,data)


def report(out,data):
    """Save a standalone human-readable record with an escaped JSON payload."""
    content=html.escape(pretty(data))
    page=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Workshop · Fit report</title>'
          '<meta name="viewport" content="width=device-width,initial-scale=1"><style>'
          'body{background:#101721;color:#e9eef5;font:16px system-ui;max-width:60rem;margin:5vw auto;padding:2em}'
          'pre{line-height:1.5;white-space:pre-wrap;overflow-wrap:anywhere}h1{color:#86e4c3}</style>'
          '<h1>Workshop · Fit report</h1><pre>'+content+'</pre></html>')
    write_new(Path(out)/"index.html",page)


def _batch(source):
    if isinstance(source,(str,Path)):
        path=Path(source)
        if path.suffix.lower()==".npz":
            with np.load(path,allow_pickle=False)as obj:
                data={key:obj[key] for key in obj.files}
                require(len(data)==len(obj.files),"Duplicate training array")
        else:
            model=open_model(path)
            data={key:model.read(key)for key in model.slots}
    else:data=dict(source)
    keys(data,["X","Y_delta","X_val","Y_val","protect"],["weights","inputs","inputs_val"])
    x,y,v,u,p=(numeric(data[k],np.float64)for k in ("X","Y_delta","X_val","Y_val","protect"))
    require(all(t.ndim==2 for t in (x,y,v,u,p))and x.shape[1]==v.shape[1]==p.shape[1]and
            len(x)==len(y)and u.shape==(len(v),y.shape[1]),"Expected aligned training, validation and protected rows")
    require(np.any(u),"Validation responses are all zero")
    w=numeric(data.get("weights",np.ones(len(x))),np.float64)
    require(w.shape==(len(x),)and np.all(w>0),"Use one positive weight per fitting row")
    train=fitting_keys(x,p,data.get("inputs"))
    val=fitting_keys(v,None,data.get("inputs_val"))
    require(not set(train).intersection(val),"Validation rows overlap fitting or protected rows")
    require(len(fitting_keys(v))==len(v),"Duplicate validation row")
    return x,y,v,u,p,w,dict(exclude=train,validation=val)


def _scores(predicted,expected):
    require(np.isfinite(predicted).all(),"Nonfinite prediction")
    prior=np.mean(expected**2,axis=1)
    error=np.mean((predicted-expected)**2,axis=1)
    before=float(np.sqrt(prior.mean()))
    after=float(np.sqrt(error.mean()))
    eps=np.finfo(float).eps*32*np.maximum(prior,error)
    return dict(baseline_rmse=before,rmse=after,relative_gain=1-after/before if before else None,
                improved=np.flatnonzero(error<prior-eps).tolist(),
                worsened=np.flatnonzero(error>prior+eps).tolist())


def _solve(arrays,rank,ridge,max_drift,min_gain,max_worsened):
    x,y,v,u,p,w,excluded=arrays
    as_int(rank,"maximum rank",1)
    require(number(ridge)>0 and number(max_drift)>=0 and 0<=number(min_gain)<1,
            "Choose positive ridge, nonnegative drift and relative gain below one")
    if max_worsened is not None:as_int(max_worsened,"allowed validation losses")
    with np.errstate(over="raise",divide="raise",invalid="raise"):
        _,s,basis=np.linalg.svd(p,full_matrices=False)
        n=int((s>s.max()*np.finfo(float).eps*max(p.shape)).sum())
        basis=basis[:n]
        def free(z):
            z=z-(z@basis.T)@basis
            return z-(z@basis.T)@basis
        # Solve on the orthogonal complement directly. Truncating the ridge
        # prediction in its own metric avoids a dense input by output inverse.
        rx=free(x)*np.sqrt(w[:,None])
        ry=y*np.sqrt(w[:,None])
        left,s,right=np.linalg.svd(rx,full_matrices=False)
        used=s>np.linalg.norm(x*np.sqrt(w[:,None]))*np.finfo(float).eps*max(rx.shape)
        require(used.any(),"Protected features leave no supported direction")
        left,s,right=left[:,used],s[used],right[used]
        radius=np.hypot(s,np.sqrt(ridge))
        c=(s/radius)[:,None]*(left.T@ry)
        q,size,t=np.linalg.svd(c,full_matrices=False)
        k=min(rank,int((size>size.max()*np.finfo(float).eps*max(c.shape)).sum()))
        require(k,"Targets have no supported correction")
        root=np.sqrt(size[:k])
        a=free((q[:,:k].T/radius*root[:,None])@right)
        b=t[:k].T*root
        predict=lambda h:(h@a.T)@b.T
        train=_scores(predict(x),y)
        val=_scores(predict(v),u)
        drift=float(np.abs(predict(p)).max())
    accepted=(drift<=max_drift and val["relative_gain"]>min_gain and
              (max_worsened is None or len(val["worsened"])<=max_worsened))
    info=dict(rank=k,guard_rank=n,ridge=ridge,train=train,validation=val,protected_max_abs=drift,
              gate="PASS"if accepted else"REJECT",fit_inputs=len(excluded["exclude"]),
              validation_inputs=len(excluded["validation"]),max_drift=max_drift,min_gain=min_gain,
              max_worsened=max_worsened)
    return a,b,info


def solve(batch,rank=8,ridge=.01,*,max_drift=1.e-5,min_gain=0.,max_worsened=0):
    """Return A, B and diagnostics. Apply B @ A only after inspecting validation and the guard."""
    return _solve(_batch(batch),rank,ridge,max_drift,min_gain,max_worsened)


def fit(path,out,rank=8,ridge=.01,*,target="projection",transpose=False,
        max_drift=1.e-5,min_gain=0.,max_worsened=0):
    """Write factors, provenance and an edit recipe only for accepted fits.

    Use stage_fit for automatic rechecking of validation after storage rounding.
    """
    arrays=_batch(path)
    a,b,info=_solve(arrays,rank,ridge,max_drift,min_gain,max_worsened)
    require(type(transpose)is bool,"Select a matrix orientation")
    with publish_dir(out)as tmp:
        if info["gate"]=="PASS":
            np.savez(tmp/"factors.npz",A=a,B=b)
            h=hashfile(tmp/"factors.npz")
            src=lambda key:dict(file="factors.npz",key=key,sha256=h)
            recipe=dict(label="Protected fit",edits=[dict(op="low_rank",target=name_ok(target),
                        A=src("A"),B=src("B"),transpose=transpose)],**arrays[-1])
            dump(tmp/"recipe.json",recipe)
            info["recipe_id"]=digest(recipe)
        dump(tmp/"fit.json",info)
        report(tmp,info)
    return info


def stage_fit(project,target,batch,*,parent="base",label="Protected fit",transpose=False,
              rank=8,ridge=.01,max_drift=1.e-5,min_gain=0.,max_worsened=0,limits=None):
    """Verify held-out responses after actual destination rounding before adding a revision."""
    arrays=_batch(batch)
    a,b,info=_solve(arrays,rank,ridge,max_drift,min_gain,max_worsened)
    require(info["gate"]=="PASS","Correction failed the floating-point validation gate")
    x,y,v,u,p,_,excluded=arrays
    op=dict(op="low_rank",target=name_ok(target),transpose=transpose,A=a,B=b)
    recipe=dict(label=label,edits=[op],limits={"collateral":0} if limits is None else limits,**excluded)
    stored={}
    def check(view):
        moved=view.response(target,np.concatenate((v,p)),transpose=transpose)
        val=_scores(moved[:len(v)],u)
        drift=float(np.abs(moved[len(v):]).max())
        require(drift<=max_drift,"Protected projection shifted after rounding")
        require(val["relative_gain"]>min_gain and (max_worsened is None or len(val["worsened"])<=max_worsened),
                "No acceptable validation gain after storage")
        stored.update(validation=val,protected_max_abs=drift,metrics=view.metrics(target))
        return True
    rev=project.stage(recipe,parent=parent,validate=check)
    return dict(revision=rev,fit=info,stored=stored)
