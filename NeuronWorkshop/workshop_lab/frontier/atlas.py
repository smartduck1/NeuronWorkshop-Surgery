"""Compute two-dimensional greedy-path regions for changes confined to the output head."""
from __future__ import annotations
import torch

def constraints(base, slopes, target, rows):
    """Each row returned is c + a*x + b*y > 0 for one competitor.
    The best unchanged competitor is sufficient for a sparse readout.
    """
    rows=list(rows)
    if (base.ndim!=1 or len(base)<2 or type(target)is not int or not 0<=target<len(base)or
        slopes.shape!=(len(rows),2)or not torch.isfinite(base).all()or not torch.isfinite(slopes).all()
        or any(type(k)is not int or not 0<=k<len(base)for k in rows)or len(set(rows))!=len(rows)):
        raise ValueError("Invalid logits, row IDs or two-direction slopes")
    base=base.detach().cpu().double()
    slopes=slopes.detach().cpu().double()
    delta = slopes[rows.index(target)] if target in rows else torch.zeros(2)
    keep = base.clone()
    keep[rows] = -torch.inf
    keep[target] = -torch.inf
    margins = [[float(base[target] - keep.max()), *delta.tolist()]] if torch.isfinite(keep.max()) else []
    for j, k in enumerate(rows):
        if k != target:
            margins.append([float(base[target] - base[k]), *(delta - slopes[j]).tolist()])
    return margins

def clip(poly, plane):
    """Clip a convex polygon by a single closed half plane."""
    c, a, b = plane
    keep = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        u = c + a * p[0] + b * p[1]
        v = c + a * q[0] + b * q[1]
        if u >= 0:
            keep.append(p)
        if (u >= 0) != (v >= 0):
            keep.append([p[i] + (q[i] - p[i]) * u / (u - v) for i in (0, 1)])
    return keep

def region(planes, r=2):
    import math
    if not math.isfinite(r)or r<=0:raise ValueError('Use a finite positive search range')
    poly = [[0, 0], [r, 0], [r, r], [0, r]]
    for row in planes:
        poly = clip(poly, row)
        if not poly:
            break
    return poly

def margin(planes, a, b):
    return min((c + a * x + b * y for c, x, y in planes))

__all__ = ['constraints', 'clip', 'region', 'margin']
