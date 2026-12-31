"""Reopen a named NPZ feature split after checking its SHA-256 digest against integrity.json."""
from __future__ import annotations
import numpy as np
from workshop_lab.speech.difficulty import digest

def read(cache, split):
    from workshop_core.common import load,inside,name_ok
    meta=load(inside(cache,"integrity.json"))
    if '/'in name_ok(split):raise ValueError('Choose a split name')
    f=inside(cache,split+".npz")
    if digest(f) != meta['hashes'][split]:
        raise ValueError('Bad feature cache ' + split)
    with np.load(f, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}

__all__ = ['read']
