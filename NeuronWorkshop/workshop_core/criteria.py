"""Score speech, OCR, images, acoustic features and other structured outputs.

All metrics are errors, with zero best. The user supplies tolerances in the
same units. Keep output units, sample rate, normalization and coordinates fixed
between observations. No alignment, remapping or gain normalization is inferred.
"""
from __future__ import annotations

import math
import unicodedata
import numpy as np

from .common import number,require

TEXT=("wer","cer")
ARRAY=("mae","rmse","max_abs","cosine_distance","box_error")
METRICS=TEXT+ARRAY


def distance(reference,hypothesis):
    """Unit insertions, substitutions and deletions. Bit-parallel Levenshtein distance."""
    if len(reference)>len(hypothesis):reference,hypothesis=hypothesis,reference
    n=len(reference)
    if n==0:return len(hypothesis)
    full=(1<<n)-1
    end=1<<(n-1)
    vp,vn=full,0
    masks={}
    for i,value in enumerate(reference):
        masks[value]=masks.get(value,0)|(1<<i)
    cost=n
    for v in hypothesis:
        pm=masks.get(v,0)
        xv=pm|vn
        xh=(((pm&vp)+vp)^vp)|pm
        plus=(vn|~(xh|vp))&full
        minus=vp&xh
        cost+=int(bool(plus&end))-int(bool(minus&end))
        plus=((plus<<1)|1)&full
        minus=(minus<<1)&full
        vp=(minus|~(xv|plus))&full
        vn=plus&xv
    return cost


def _units(v,policy,ignore_case):
    require(type(v)is str,"Provide text answers for WER and CER")
    text=unicodedata.normalize("NFC",v)
    if ignore_case:text=text.casefold()
    parts=text.split()
    result=parts if policy=="wer" else " ".join(parts)
    require(len(result)<=65536,"Split long passages into separate questions")
    return result


def _array(v,mode):
    require(type(v)is list,"Use numerical output arrays")
    data=np.asarray(v)
    require(data.dtype.kind in "iuf" and data.size>0 and np.isfinite(data).all(),
            "Use finite arrays with explicit shapes")
    out=data.astype(np.float64,copy=False)
    if mode=="box_error":
        require(out.shape==(4,)and np.all(out[:2]<out[2:]),"Use one [left, top, right, bottom] box")
    if mode=="cosine_distance":
        require(np.any(out!=0),"A zero vector has no cosine direction")
    return out


def validate(case):
    """Check target data and limits before running an expensive evaluation."""
    mode=case["grade"]
    require("tolerance"in case and number(case["tolerance"])>=0,"Set a nonnegative error tolerance")
    if "max_drift"in case:
        require(number(case["max_drift"])>=0,"Set a nonnegative regression allowance")
    if "reference_error" in case:
        require("max_drift" in case and number(case["reference_error"])>=0,
                "A reference error requires a nonnegative bound and max_drift")
    if "min_improvement" in case:
        require(number(case["min_improvement"])>0,"Set a positive minimum quality gain")
    if mode in TEXT:
        ignore=case.get("ignore_case",False)
        require(type(ignore)is bool,"ignore_case must be boolean")
        for v in case["accept"]:_units(v,mode,ignore)
        return
    require(mode in ARRAY and "ignore_case" not in case,"Invalid numerical comparison settings")
    shapes={_array(v,mode).shape for v in case["accept"]}
    require(len(shapes)==1,"Alternate arrays must have the same shape")


def _error(a,b,mode):
    require(a.shape==b.shape,"Mismatched model output shape")
    if mode=="cosine_distance":
        a,b=a/np.max(np.abs(a)),b/np.max(np.abs(b))
        u,v=a.ravel(),b.ravel()
        return float(np.clip(1.-(u@v)/(np.linalg.norm(u)*np.linalg.norm(v)),0.,2.))
    if mode=="box_error":
        overlap=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
        common=overlap.prod()
        union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-common
        require(union>0,"Invalid bounding box union")
        return float(np.clip(1.-common/union,0.,1.))
    delta=np.abs(a-b)
    peak=float(delta.max())
    if mode=="max_abs"or not peak:return peak
    scaled=delta/peak
    if mode=="mae":return peak*float(scaled.mean())
    return peak*math.sqrt(float(np.mean(scaled*scaled)))


def error(case,answer):
    """Best matching reference. Invalid output types or geometries receive no finite score."""
    mode=case["grade"]
    try:
        if mode in TEXT:
            ignore=case.get("ignore_case",False)
            words=_units(answer,mode,ignore)
            refs=[_units(x,mode,ignore)for x in case["accept"]]
            # An empty reference has denominator one. Any insertion incurs a real cost.
            return min(distance(ref,words)/max(1,len(ref))for ref in refs)
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            got=_array(answer,mode)
            result=min(_error(_array(x,mode),got,mode)for x in case["accept"])
        return result if math.isfinite(result)else None
    except (ArithmeticError,ValueError,TypeError):
        return None


def profile(case,trials,labels):
    """Compare worst repeated errors, optionally protecting the best earlier worst-case bound."""
    history=[]
    for key,passes in zip(labels,trials,strict=True):
        values=[r["error"]for r in passes]
        worst=max(values)if all(x is not None for x in values)else None
        history.append(dict(revision=key,worst=worst))
    best=None
    if "reference_error" in case:
        best=dict(revision="reference",worst=case["reference_error"])
    first=None
    floor=case.get("max_drift")
    for i,row in enumerate(history):
        value=row["worst"]
        row["blocked"]=bool(floor is not None and best is not None and
                              (value is None or value>best["worst"]+floor))
        if i and row["blocked"] and first is None:
            first=dict(reference=best["revision"],first_observed_bad=row["revision"])
        if i+1<len(history) and value is not None and (best is None or value<best["worst"]):
            best=row
    a,b=history[0]["worst"],history[-1]["worst"]
    blocked=history[-1]["blocked"]
    gain=bool(a is not None and b is not None and "min_improvement"in case and
              a-b>=case["min_improvement"] and not blocked)
    return dict(metric=case["grade"],before=a,after=b,improvement=a-b if a is not None and b is not None else None,
                max_drift=case.get("max_drift"),best_previous=best,blocked=blocked,history=history,
                min_improvement=case.get('min_improvement'),gain=gain,first_drift=first)
