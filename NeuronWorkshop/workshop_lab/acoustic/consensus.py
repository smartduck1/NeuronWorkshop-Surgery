"""Screen expert votes on training data. Validate a frozen choice separately before deployment."""
from __future__ import annotations
import numpy as np
import itertools


def _panels(scores,base,allowed):
    if not isinstance(scores,dict) or base not in scores:
        raise ValueError("Select a baseline")
    panels={k:np.asarray(v,np.float32) for k,v in scores.items()}
    p=panels[base]
    if (p.ndim!=2 or not p.shape[0] or p.shape[1]<2 or
        any(v.shape!=p.shape or not np.isfinite(v).all() or v.min()<0 or
            not np.allclose(v.sum(1),1,atol=2e-5) for v in panels.values())):
        raise ValueError("Aligned probability matrices required")
    ids=list(range(p.shape[1])) if allowed is None else list(allowed)
    if len(set(ids))!=len(ids) or len(ids)<2 or any(type(j)is not int or not 0<=j<p.shape[1] for j in ids):
        raise ValueError("Choose at least two unique classes")
    return panels,p,ids


def choose(y,scores,*,base="r00",leaders=None,reviewers=None,allowed=None,max_peers=2,
        caps=(.25,.4,.55,.65,.8,.95),floors=(.25,.35,.45,.55,.65,.75,.85,.95),
        budgets=(("cautious",0,10),("balanced",9,5),("wide",40,2))):
    """Rank candidate interventions on a calibration set, including actual losses and gains."""
    panels,p,ids=_panels(scores,base,allowed)
    labels=np.asarray(y)
    if labels.shape!=(len(p),) or labels.dtype.kind not in "iu" or labels.min()<0 or labels.max()>=p.shape[1]:
        raise ValueError("Missing or invalid class labels")
    leaders=list(leaders) if leaders is not None else [k for k in panels if k!=base]
    reviewers=list(reviewers) if reviewers is not None else [k for k in panels if k!=base]
    if (base in leaders+reviewers or not set(leaders+reviewers)<=panels.keys() or
        type(max_peers)is not int or max_peers<0 or max_peers>len(panels)+2 or
        not all(0<x<=1 for x in caps) or not all(0<=x<=1 for x in floors)):
        raise ValueError("Invalid peers or confidence thresholds")
    old=p.argmax(1)
    high=p.max(1)
    unique=(p==high[:,None]).sum(1)==1
    contenders=[]
    for name in leaders:
        winner=panels[name].argmax(1)
        strength=panels[name].max(1)
        possible=(old!=winner)&np.isin(old,ids)&np.isin(winner,ids)&unique
        for n in range(max_peers+1):
            for extra in itertools.combinations([j for j in reviewers if j!=name],n):
                agree=possible.copy()
                for vote in extra:agree &= panels[vote].argmax(1)==winner
                for cap in caps:
                    for floor in floors:
                        mask=agree&(high<np.float32(cap))&(strength>=np.float32(floor))
                        fixed=int(np.count_nonzero(mask&(labels==winner)))
                        lost=int(np.count_nonzero(mask&(labels==old)))
                        contenders.append(dict(base=base,leader=name,peers=list(extra),allowed=ids,
                            cap=float(cap),floor=float(floor),fixed=fixed,lost=lost,changes=int(mask.sum())))
    picks=[]
    for name,limit,penalty in budgets:
        pool=[r for r in contenders if r['lost']<=limit and r['fixed']>0]
        if not pool:continue
        best=max(pool,key=lambda r:(r['fixed']-penalty*r['lost'],-r['lost'],-r['changes'],-len(r['peers']),r['floor']))
        if not any(r['config']==best for r in picks):
            picks.append(dict(name=name,config=best))
    return picks,contenders


def route(scores,c):
    """Reproduce the compiled graph's winning class using probability panels."""
    panels,p,ids=_panels(scores,c.get('base','r00'),c.get('allowed'))
    expert=panels[c['leader']]
    old=p.argmax(1)
    new=expert.argmax(1)
    active=np.isin(old,ids)&np.isin(new,ids)&(old!=new)&(p.max(1)<np.float32(c['cap']))&(expert.max(1)>=np.float32(c['floor']))
    active&=(p==p.max(1,keepdims=True)).sum(1)==1
    for n in c.get('peers',[]):active&=panels[n].argmax(1)==new
    return np.where(active,new,old)


def compile_head(base,advisors,c,*,output=None):
    """Bake selected peer and confidence decisions into one directly executable graph."""
    from workshop_core.graph import ensemble
    return ensemble(base,advisors,c,output=output)


__all__=["choose","route","compile_head"]
