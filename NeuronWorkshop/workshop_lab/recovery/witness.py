"""Independent verification of tokenizer inputs, decoded outputs, masks and checkpoint bytes."""
from __future__ import annotations
from workshop_lab.recovery.verdict import require

def nearest(original, target, actual, d):
    """Check candidate versus both neighbors. Ties require an even low bit."""
    import numpy as np

    def f(b):
        return (b.astype('<u4') * 65536).view('<f4').astype(np.float64)

    def u(buf):
        return np.frombuffer(buf, dtype='<u2')
    require(type(d)in (float,int)and 0<d<100 and len(original)==len(target)==len(actual)>0 and len(actual)%2==0,"Unmatched blend inputs")
    code = u(actual)
    desired = (f(u(original)) * (100 - d) + f(u(target)) * d) / 100
    positive = code & 32767
    value = f(positive)
    below = f(np.maximum(positive, 1) - 1)
    above = f(positive + 1)
    absolute = np.abs(desired)
    dist = np.abs(value - absolute)
    require(np.isfinite(value).all() and (np.signbit(f(code)) == np.signbit(desired)).all(), 'sign or magnitude mismatch')
    for next_value in (below, above):
        alt = np.abs(next_value - absolute)
        require(((dist < alt) | (dist == alt) & (positive & 1 == 0)).all(), 'wrong rounding')

__all__ = ['nearest']
