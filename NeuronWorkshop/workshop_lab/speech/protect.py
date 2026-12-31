"""Route a classifier back to baseline probabilities for specified baseline winners."""
import numpy as np
from workshop_core.graph import _load,_same,_indices,Composer

def protect(original,candidate,codes,*,output=None,labels=None):
    a,b=_load(original),_load(candidate)
    output,n=_same(a,b,output)
    if labels is not None:
        labels=list(labels)
        if len(set(labels))!=n or len(labels)!=n:raise ValueError("Invalid class order")
        codes=[labels.index(k)for k in codes]
    codes=_indices(codes,n)
    g=Composer(a)
    base=g.lift(output)
    changed=g.graft(b,output)
    winner=g.op('ArgMax',base,axis=1,keepdims=1)
    frozen=g.op('Gather',g.const(np.isin(np.arange(n),codes)),winner,axis=0)
    g.op('Where',frozen,base,changed,outputs=[output])
    return g.finish()

__all__=['protect']
