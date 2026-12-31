"""Interpolate selected BF16 coda tensors in float64 and round once to nearest even."""
from __future__ import annotations
import re
from workshop_lab.recovery.verdict import require

def split(name):
    m = re.fullmatch('f([0-9]{2})_(.+)', name)
    if not m:
        return (name, 100)
    require(0 < int(m[1]) < 100 and m[2] not in ('orig', 'base', 'full'), 'invalid blend')
    return (m[2], int(m[1]))

def blend(a, b, d):
    import numpy as np
    require(type(d)in (float,int) and 0 < d < 100 and len(a) == len(b)>0 and (len(a) % 2 == 0), 'invalid interpolation')

    def decode(x):
        bits = np.frombuffer(x, dtype='<u2').astype('<u4') << 16
        return bits.view('<f4').astype('float64')
    x = (decode(a) * (100 - d) + decode(b) * d) / 100
    _, powers = np.frexp(x)
    scale = np.maximum(powers - 8, -133)
    nearest = np.rint(np.ldexp(x, -scale))
    value = np.ldexp(nearest, scale).astype('<f4')
    require(np.isfinite(value).all(), 'non-finite')
    raw = value.view('<u4')
    require(not (raw & 65535).any(), 'BF16 alignment')
    return (raw >> 16).astype('<u2').tobytes()

__all__ = ['split', 'blend']
