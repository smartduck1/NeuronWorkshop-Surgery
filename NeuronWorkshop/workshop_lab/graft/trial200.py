"""Grade paired or grouped trials, including counterfactual controls from a shared input."""
from __future__ import annotations
import numpy as np
from workshop_lab.graft.splice200 import score


def metric(d,ids,preds,*,split="test",width=2):
    """Report individual, paired, position and class accuracy counts."""
    if not preds:raise ValueError("No candidates")
    indices=d[split+"_target"].to(ids.device)
    stats={}
    for name,p in preds.items():
        p=p.to(ids.device)
        a=score(p,ids,d,split,width=width)
        ok=p.eq(ids[indices])
        block=p.reshape(-1,width)
        counts=ok.reshape(-1,width).sum(0).tolist()
        a.update(answers_changed=int((block!=block[:,:1]).any(1).sum()),positions=counts,
                 classes=[int(ok[indices==c].sum())for c in range(len(ids))])
        if width==2:a.update(left=counts[0],right=counts[1])
        stats[name]=a
    return stats


def paired(preds,d,ids,*,comparisons=None,split="test",width=2,repeats=10000,seed=515511):
    """Bootstrap whole groups together. Select test comparisons before inspecting results."""
    if type(repeats)is not int or repeats<2:raise ValueError("Choose at least two draws")
    metric(d,ids,preds,split=split,width=width)
    y=ids[d[split+"_target"].to(ids.device)]
    rng=np.random.default_rng(seed)
    pairs={}
    if comparisons is None:
        comparisons=[("pure","pure_null"),("woven","woven_null"),("relay","relay_null"),("woven","pure")]
    for a,b in comparisons:
        name=a+" vs "+b
        if a==b or name in pairs or a not in preds or b not in preds:raise ValueError("Invalid comparison")
        good,other=[preds[k].to(ids.device).eq(y).long()for k in (a,b)]
        delta=(good-other).cpu().numpy().reshape(-1,width).mean(1)
        boot=np.empty(repeats)
        for i in range(0,repeats,max(1,min(512,1_000_000//len(delta)))):
            xs=boot[i:i+max(1,min(512,1_000_000//len(delta)))]
            xs[:]=delta[rng.integers(0,len(delta),size=(len(xs),len(delta)))].mean(1)
        pairs[name]=dict(wins=int((good>other).sum()),losses=int((other>good).sum()),
                difference=float(delta.mean()),pair_resampling_interval=np.quantile(boot,[.025,.975]).tolist())
    if not pairs:raise ValueError("No paired comparisons")
    return pairs


__all__=['paired','metric']
