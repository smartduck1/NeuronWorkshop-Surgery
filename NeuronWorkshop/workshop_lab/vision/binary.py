"""Stream model storage metrics and decode E4M3 floating point bytes."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable
import numpy as np

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def take(f, start, count):
    require(start >= 0 and count >= 0, 'negative range')
    f.seek(start)
    data = f.read(count)
    require(len(data) == count, 'short tensor range')
    return data

@dataclass(frozen=True)
class Layout:
    name: str
    shape: tuple[int, ...]
    offset: int
    size: int
    dtype: str
    source: str
    layer: int | None = None
    expert: int | None = None

    def record(self):
        row = dict(key=self.name, shape=list(self.shape), bytes=self.size, dtype=self.dtype, zero_basis='decoded', source=self.source, ops=[])
        if self.layer is not None:
            row['layer'] = self.layer
        if self.expert is not None:
            row['expert'] = self.expert
        return row

def stream_metrics(f, t: Layout, block: int, size: int, decode: Callable, *, stripe=1 << 19, basis='decoded', reader=None):
    """Aggregate exact counts, RMS and energy participation over whole rows.

    Chunk boundaries never split a codec block. Invalid values remain invalid
    and never qualify as dead or exact. Raw matrices have rows on axis zero.
    """
    require(t.shape and all(type(i)is int and i>0 for i in (*t.shape,block,size,stripe)), 'invalid tensor or stripe dimensions')
    n = math.prod(t.shape)
    width = math.prod(t.shape[1:])
    rows = t.shape[0]
    require(n % block == 0 and t.size == n // block * size, 'storage size mismatch for ' + t.name)
    row_mode = len(t.shape) > 1
    if not row_mode:
        rows, width = (1, n)
    step = block // math.gcd(width, block)
    require(rows % step == 0 and 0 < width * step <= 1 << 24, 'unaligned or excessive row length ' + t.name)
    nrows = max(1, stripe // (width * step)) * step
    active = invalid = dead = zero_blocks = 0
    ss = qq = peak = 0.0
    exact = t.dtype in ('F32', 'float32')
    for i in range(0, rows, nrows):
        nr = min(rows - i, nrows)
        raw = take(f, t.offset + i * width // block * size, nr * width // block * size) if reader is None else reader(i, nr)
        x = decode(raw, nr, width)
        require(x.size == nr * width and x.dtype.kind in 'fiu', 'wrong decoder result')
        x = x.reshape(nr, width)
        valid = np.isfinite(x)
        valid_n = int(np.count_nonzero(valid))
        if valid_n != x.size:
            invalid += x.size - valid_n
            exact = False
        if row_mode:
            dead += int(np.count_nonzero(~np.any(x, axis=1)))
        if block > 1:
            zero_blocks += int(np.count_nonzero(~np.any(x.reshape(-1, block), axis=1)))
        y = (x if valid_n == x.size else x[valid]).astype(np.float64)
        if not y.size:
            continue
        active += int(np.count_nonzero(y))
        peak = max(peak, abs(float(y.min())), abs(float(y.max())))
        if exact and (peak > 65504 or not np.array_equal(y, y.astype('f2').astype('f8'))):
            exact = False
        with np.errstate(under='ignore', over='ignore'):
            y *= y
            ss += float(y.sum())
            y *= y
            qq += float(y.sum())
    finite = math.isfinite(ss) and math.isfinite(qq)
    out = t.record()
    out.update(elements=n, active=active, invalid=invalid, zero=n - invalid - active, density=active / n, energy_fraction=(min(1.0, ss / qq * ss / n) if qq else 0.0) if finite else None, rms=math.sqrt(ss / n) if finite else None, peak=peak, dead_channels=dead if row_mode else None, axis=0 if row_mode else None, rail=None, exact_fp16=bool(exact), zero_basis=basis)
    if block > 1:
        out.update(block_size=block, zero_blocks=zero_blocks)
    return out

def e4m3(c):
    """Decode one E4M3FN byte. Invalid encodings stay NaN for the density audit."""
    if isinstance(c,np.integer):c=int(c)
    require(type(c)is int and 0<=c<256,'expected a byte')
    a = c & 127
    if a == 127:
        return math.nan
    return (-1 if c & 128 else 1) * ((a & 7) / 512 if a < 8 else (1 + (a & 7) / 8) * 2.0 ** ((a >> 3) - 7))

__all__ = ['Layout','stream_metrics', 'e4m3']
