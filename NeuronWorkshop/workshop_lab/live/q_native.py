"""Inspect BF16 storage and reproduce rounding in NumPy before testing a change."""
from __future__ import annotations
import numpy as np
from workshop_lab.live.native_q4_base import check

def asbf(a):
    v = np.ascontiguousarray(a, dtype='<f4').view('<u4')
    res = (v + 32767 + (v >> 16 & 1) >> 16).astype('<u2')
    check(np.isfinite(asfloat(res)).all(), 'invalid BF16')
    return res

def asfloat(v):
    return (v.astype('<u4') << 16).view('<f4')

def rounded(v):
    return asfloat(asbf(v))

__all__ = ['asbf', 'asfloat', 'rounded']
