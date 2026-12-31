"""Compute when fixed-feature weight edits improve, preserve or lose labeled answers."""
from __future__ import annotations
import numpy as np

def intervals(base, target, y):
    a = np.asarray(base, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    y = np.asarray(y)
    if a.ndim != 2 or a.shape != b.shape or y.shape != (len(a),) or (a.shape[1] < 2) or (len(a) == 0) or (not np.isfinite(a).all()) or (not np.isfinite(b).all()) or (y.dtype.kind not in 'iu') or (y.min() < 0) or (y.max() >= a.shape[1]):
        raise ValueError('Incompatible logits or labels')
    idx = np.arange(len(a))
    gap = a[idx, y, None] - a
    slope = b[idx, y, None] - b - gap
    if not np.isfinite(gap).all()or not np.isfinite(slope).all():raise ValueError('Logit differences overflowed')
    strict = np.arange(a.shape[1])[None, :] < y[:, None]
    impossible = np.any((slope == 0) & ((gap < 0) | (gap == 0) & strict), axis=1)
    edge = np.divide(-gap, slope, out=np.zeros_like(gap), where=slope != 0)
    low = np.where(slope > 0, np.where(strict, np.nextafter(edge, np.inf), edge), -np.inf).max(1)
    high = np.where(slope < 0, np.where(strict, np.nextafter(edge, -np.inf), edge), np.inf).min(1)
    low[impossible] = np.inf
    high[impossible] = -np.inf
    return (low, high)

def sweep(base, target, y, grid, mask=None):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or not len(grid) or (not np.isfinite(grid).all()) or (np.diff(grid) <= 0).any():
        raise ValueError('Require increasing finite gains')
    lo, hi = intervals(base, target, y)
    original = np.asarray(base).argmax(1) == y
    if mask is None:
        mask = np.ones(len(original), dtype=bool)
    if np.asarray(mask).dtype.kind != 'b' or np.asarray(mask).shape != original.shape:
        raise ValueError('Bad mask')
    starts = np.searchsorted(grid, lo, side='left')
    ends = np.searchsorted(grid, hi, side='right')

    def counts(valid):
        changes = np.zeros(len(grid) + 1, dtype=np.int64)
        eligible = valid & (starts < ends)
        np.add.at(changes, starts[eligible], 1)
        np.add.at(changes, ends[eligible], -1)
        return changes.cumsum()[:-1]
    fixed = counts(mask & ~original)
    lost = (mask & original).sum() - counts(mask & original)
    return (fixed, lost)

__all__ = ['intervals', 'sweep']
