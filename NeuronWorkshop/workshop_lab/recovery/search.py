"""Prioritize unmeasured switches using outcome-specific kernel regression.

Use binary masks of any consistent width and explicit per-question pass maps,
one per measured configuration. Estimates are hypotheses, never evidence.
The empty mask is the control. Supply a reference separately to preserve
additional wins from another branch.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np


def coordinates(name):
    if not isinstance(name,str) or not name or set(name)-set('01'):
        raise ValueError("Expected a nonempty binary switch mask")
    return tuple(map(int,name))


def normalize(bits):
    seq=list(bits)
    if not seq or any(x not in (0,1)for x in seq):
        raise ValueError("Expected a nonempty binary vector")
    return "".join(str(int(x))for x in seq)


def _panels(data,primary,guards,references):
    if not isinstance(data,Mapping)or not data:raise ValueError("Supply measured switches")
    masks=sorted(data)
    width=len(coordinates(masks[0]))
    if any(len(coordinates(m))!=width for m in masks):
        raise ValueError("Mask widths differ")
    zero="0"*width
    if zero not in data:raise ValueError("Measure the all-off control first")
    fields=sorted(data[zero])
    if not fields or any(set(data[m])!=set(fields)or any(t not in (0,1)for t in data[m].values())for m in masks):
        raise ValueError("Use paired binary outcomes for every case")
    primary=set(primary)
    guards=set(guards)
    if not (primary|guards)<=set(fields):raise ValueError("Unknown outcome")
    for m in [zero,*references]:
        if m not in data:raise ValueError("Missing protected reference")
        guards.update(k for k,ok in data[m].items()if ok)
    return masks,width,fields,primary,guards


def rank(data,*,primary=(),guards=(),references=()):
    """Sort measured branches by lost prior wins, missing goals, total gain, then size."""
    masks,width,keys,primary,guards=_panels(data,primary,guards,references)
    base=data['0'*width]
    results=[]
    for name in masks:
        good={k for k in keys if data[name][k]}
        lost=sorted(guards-good)
        miss=sorted(primary-good)
        gained=sorted(k for k in good if not base[k])
        results.append(dict(name=name,score=len(good),gained=gained,lost=lost,missing=miss,
                           guard_misses=lost,swaps=name.count("1"),retains_all=not miss and not lost))
    return sorted(results,key=lambda r:(len(r["lost"]),len(r["missing"]),-r["score"],r["swaps"],r["name"]))


def _sample(pool,dim,budget,rng):
    blocked=set(pool)
    if dim<=18 and (1<<dim)<=budget+len(blocked):
        return [format(i,f"0{dim}b")for i in range(1<<dim) if format(i,f"0{dim}b")not in blocked]
    candidates=set()
    for i in range(budget*5):
        a=pool[int(rng.integers(len(pool)))]
        if i%4<2:
            j=int(rng.integers(dim))
            c=a[:j]+("1"if a[j]=="0"else"0")+a[j+1:]
        elif i%4==2:
            b=pool[int(rng.integers(len(pool)))]
            c=normalize(int(x)|int(y)for x,y in zip(a,b))
        else:
            c=normalize(rng.random(dim)<rng.uniform(.03,.97))
        if c not in blocked:candidates.add(c)
        if len(candidates)>=budget:break
    return sorted(candidates)


def propose(data,count=10,seed=41237,*,primary=(),guards=(),references=(),budget=4096,candidates=None):
    """Predict likely fixes and losses per case using two Hamming-length scales and diversity.

    'uncertainty' is kernel interpolation uncertainty, not a calibrated
    probability. A measured loss must be retested after any proposed repair.
    """
    masks,width,keys,primary,guards=_panels(data,primary,guards,references)
    if type(count)is not int or count<=0 or type(budget)is not int or not count<=budget:
        raise ValueError("Invalid suggestion budget")
    if len(masks)>4096 or width*budget>64_000_000:
        raise ValueError("Reduce the candidate budget or screen a smaller group")
    if candidates is None:
        pool=_sample(masks,width,budget,np.random.default_rng(seed))
    else:
        pool=sorted(set(candidates)-set(masks))
        if len(pool)>budget or any(len(coordinates(m))!=width for m in pool):
            raise ValueError("Invalid candidate width or budget")
    if not pool:return []
    x=np.array([coordinates(m)for m in masks],float)
    z=np.array([coordinates(m)for m in pool],float)
    y=np.array([[data[m][k] for k in keys]for m in masks],float)
    def kernel(a,b):
        d=np.maximum(0,a.sum(1)[:,None]+b.sum(1)[None,:]-2*a@b.T)
        return .55*np.exp(-d/max(1,width/9))+.45*np.exp(-d/max(2,width/2))
    gram=kernel(x,x)+np.eye(len(x))*.06
    mean=y.mean(0)
    beta=np.linalg.solve(gram,y-mean)
    focus=[i for i,k in enumerate(keys)if k in primary]or [i for i,k in enumerate(keys)if k not in guards]
    saved=[i for i,k in enumerate(keys)if k in guards]
    base=y[0]
    stats=[]
    # Bound intermediate arrays on large question panels.
    tile=max(1,min(512,2_000_000//max(len(keys),len(masks))))
    inv=np.linalg.solve(gram,np.eye(len(gram)))
    for start in range(0,len(z),tile):
        cut=z[start:start+tile]
        cross=kernel(cut,x)
        pred=np.clip(mean+cross@beta,0,1)
        uncertainty=np.sqrt(np.maximum(0,1-((cross@inv)*cross).sum(1)))
        weakest=pred[:,focus].min(1)if focus else np.ones(len(cut))
        mean_goal=pred[:,focus].mean(1)if focus else np.ones(len(cut))
        risk=(1-pred[:,saved]).sum(1)if saved else np.zeros(len(cut))
        fixes=(pred*(1-base)).sum(1)
        score=mean_goal+.8*weakest+(fixes-3*risk)/len(keys)-.04*cut.mean(1)
        stats.extend(zip(score,uncertainty,risk,fixes))
    score,uncertainty,risk,fixes=np.array(stats).T
    selected=[]
    diversity=np.zeros(len(pool))
    for i in range(min(count,len(pool))):
        values=score+(.48 if i%3==0 else .16)*uncertainty-.48*diversity
        j=int(np.argmax(values))
        p=np.clip(mean+kernel(z[j:j+1],x)@beta,0,1)[0]
        selected.append(dict(name=pool[j],estimated_weakest=keys[int(np.argmin(p))],
                             rank_signal=float(values[j]),uncertainty=float(uncertainty[j]),
                             predicted_fixes=float(fixes[j]),predicted_guard_losses=float(risk[j]),
                             risk_cases=sorted(guards,key=lambda k:(p[keys.index(k)],k))[:5]))
        score[j]=-np.inf
        diversity=np.maximum(diversity,kernel(z,z[j:j+1]).ravel())
    return selected

__all__=["coordinates","normalize","rank","propose"]
