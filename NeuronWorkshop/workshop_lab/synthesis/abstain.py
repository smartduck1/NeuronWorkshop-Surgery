"""Optional conservative classification by independent full-vocabulary agreement and a validation-set margin."""
from __future__ import annotations
import numpy as np

def decide(policy, parent, kind, logits, vocab):
    v = np.asarray(logits)
    if policy['model'] != parent or not 0<policy['quantile']<1:
        raise ValueError('wrong calibration')
    t = policy['minimum'][kind]
    if v.ndim!=1 or len(v)<2 or len(v)!=policy.get('classes',len(v)) or not np.isfinite(v).all() or (not np.isfinite(t)) or (t < 0):
        raise ValueError('invalid scores')
    a = np.sort(v)
    return int(vocab) if vocab==v.argmax() and a[-1]>a[-2] and float(a[-1])-float(a[-2])>=t else None

__all__ = ['decide']
