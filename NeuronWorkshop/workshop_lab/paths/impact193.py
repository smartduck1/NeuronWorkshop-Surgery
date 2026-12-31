"""Calibrate physical movement estimates for prioritizing expensive replay.

This magnitude is not a signed quality estimate. A large score may indicate a
beneficial edit, a regression or simply a different valid answer. Always replay
promising changes. Provide independent calibration examples for error bands.
"""
from __future__ import annotations
from workshop_core.common import require as need, name_ok
import numpy as np


def _xy(x,y):
    x,y=np.asarray(x,dtype="d"),np.asarray(y,dtype="d")
    need(x.ndim==2 and x.size and y.shape==(len(x),)and np.isfinite(x).all()and np.isfinite(y).all()
         and x.min()>=0 and y.min()>=0,"Expected nonnegative per-site features and measured movement")
    return x,y


def fit(j,local,measured,*,ridge=.01,calibration=None,coverage=.9):
    """Fit a direction-specific magnitude predictor on explicit development observations.

    calibration is an independent pair (features, responses). Use only
    disjoint examples with the same measurement procedure. The optional
    interval is marginal, and can be unreliable after distribution shifts
    or selection based on the scores.
    """
    key=name_ok(str(j))
    x,y=_xy(local,measured)
    need(0<ridge<float("inf")and 0<coverage<1 and len(x)>=2,"Invalid fit settings")
    log=np.log(x+1e-7)
    mu=log.mean(0)
    sd=log.std(0)
    sd[sd<1e-12]=1.
    z=(log-mu)/sd
    rhs=y-y.mean()
    if z.shape[1]<=len(z):
        coef=np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]),z.T@rhs)
    else:
        coef=z.T@np.linalg.solve(z@z.T+ridge*np.eye(len(z)),rhs)
    spec=dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),mean=float(y.mean()),
              maximum=float(y.max()),fit=len(x),ridge=float(ridge))
    need(np.isfinite(coef).all(),"Unstable response model")
    table={key:spec}
    if calibration is not None:
        a,b=_xy(*calibration)
        need(a.shape[1]==x.shape[1],"Mismatched calibration features")
        rank=int(np.ceil(coverage*(len(a)+1)))
        need(rank<=len(a),"Insufficient calibration measurements for this level")
        error=np.abs(b-np.array([forecast(table,key,v)for v in a]))
        spec.update(radius=float(np.sort(error)[rank-1]),calibration=len(a),
                    coverage=coverage,mae=float(error.mean()))
    return table


def forecast(table,j,local):
    """Estimate response movement. Use bounds when calibration errors were measured."""
    need(str(j)in table,"Weight layer not calibrated")
    w=table[str(j)]
    vec,mu,sd,coef=[np.asarray(k,dtype="d")for k in (local,w["mu"],w["sd"],w["coef"])]
    need(vec.ndim==1 and vec.size and vec.shape==mu.shape==sd.shape==coef.shape
         and all(np.isfinite(k).all()for k in (vec,mu,sd,coef))
         and np.isfinite(w["mean"])and 0<=w["maximum"]<float("inf")
         and sd.min()>0 and vec.min()>=0,"Invalid calibration or query")
    x=(np.log(vec+1e-7)-mu)/sd
    value=w["mean"]+x@coef
    need(np.isfinite(value),"Unstable response prediction")
    return float(np.clip(value,0.,w["maximum"]*1.5))


def bounds(table,j,local):
    """Return a nonnegative interval at the calibration level."""
    value=forecast(table,j,local)
    w=table[str(j)]
    need("radius"in w and 0<=w["radius"]<float("inf"),"Missing calibration error")
    return dict(prediction=value,low=max(0.,value-w["radius"]),high=value+w["radius"],
                coverage=w["coverage"],calibration=w["calibration"])


__all__=['forecast','fit','bounds']
