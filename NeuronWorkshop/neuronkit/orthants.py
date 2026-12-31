"""Compile two monotone signals into a small union of cooperating neurons.

A single conjunction can fail even when every approved activation is
separated from every forbidden activation. The minimum of each positive
column may come from different examples. This fitter allows several
conjunctions and maximizes their common empirical separation.

Use real calibration states, fixed signs and physically meaningful units.
All guarantees refer to those rows, treated as fp32. Directly verify the
assembled network, novel inputs and every storage or kernel change.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from .stateflow import _tensor
from .object_store import require
from .systems import finite


class Union(nn.Module):
    """Max across rules of the product of two bounded linear ramps.

    Bands has shape [rules,2,2]. The last axis holds the off and on
    boundaries. The two incoming signals form the last axis of x.
    """

    def __init__(self, bands, *, block=8):
        super().__init__()
        require(
            _tensor(bands, 3) and bands.shape[1:] == (2, 2) and type(block) is int and block > 0,
            "need pairs of ramp bands and a positive tile size",
        )
        b = bands.detach().float().clone().contiguous()
        w = b[..., 1] - b[..., 0]
        require(finite(b) and finite(w) and (w > 0.0).all(), "collapsed bands")
        self.register_buffer("bands", b)
        self.block = block
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.is_floating_point()
            and x.ndim >= 1
            and x.numel()
            and x.shape[-1] == 2
            and x.device == self.bands.device
            and self.bands.dtype == torch.float32,
            "expected two incoming neural signals",
        )
        u = x.float().unsqueeze(-2)
        out = None
        for band in self.bands.split(self.block):
            a, b = band.unbind(-1)
            v = ((u - a) / (b - a)).clamp(0.0, 1.0).prod(-1).amax(-1, keepdim=True)
            out = v if out is None else torch.maximum(out, v)
        return out


@dataclass(frozen=True)
class Fit:
    bands: torch.Tensor | None
    report: dict
    limiting: tuple[int, int]
    blocked: torch.Tensor
    witnesses: torch.Tensor

    def module(self, **kw):
        require(self.bands is not None, "no verified union")
        return Union(self.bands, **kw)


def _frontier(x, ids, positive):
    """Positive minima and negative maxima, each in increasing first coordinate."""
    u = x[ids]
    if not positive:
        u = -u
    order = np.lexsort((u[:, 1], u[:, 0]))
    y = u[order, 1]
    keep = np.r_[True, y[1:] < np.minimum.accumulate(y)[:-1]]
    chosen = ids[order[keep]]
    return chosen if positive else chosen[::-1].copy()


def _closest(p, n, s):
    # As a negative index advances, the first deficit falls and the
    # second rises. The best maximum is at the crossing or just before.
    low = np.zeros(len(p), dtype=np.int64)
    high = np.full_like(low, len(n) - 1)
    for _ in range((len(n) - 1).bit_length()):
        m = (low + high) // 2
        a = (p[:, 0] - n[m, 0]) / s[0]
        b = (p[:, 1] - n[m, 1]) / s[1]
        up = (a > b) & (low < high)
        low = np.where(up, m + 1, low)
        high = np.where(up, high, m)
    other = np.maximum(low - 1, 0)
    g0 = ((p - n[low]) / s).max(1)
    g1 = ((p - n[other]) / s).max(1)
    return np.minimum(g0, g1), np.where(g0 <= g1, low, other)


def _first_failure(x, negative, unit, gap):
    # Negative axis sorted in increasing order. The first j whose
    # normalized deficit is strictly below gap (or len if absent).
    left = 0
    right = len(negative)
    while left < right:
        j = (left + right) // 2
        if (x - negative[j]) / unit < gap:
            right = j
        else:
            left = j + 1
    return left


def _rules(p, n, s, gap):
    """Longest feasible prefix. A rule covering points i and j covers all between.

    The component minima are p[i,0] and p[j,1]. Negatives not rejected
    by the first coordinate form a suffix of n. Its first element has
    the largest second coordinate. Each next starting row conflicts with
    its predecessor by that element, so no rule can replace two starts.
    """
    first = 0
    records = []
    while first < len(p):
        q = _first_failure(p[first, 0], n[:, 0], s[0], gap)
        end = len(p)
        if q < len(n):
            lo = first
            while lo < end:
                mid = (lo + end) // 2
                if (p[mid, 1] - n[q, 1]) / s[1] < gap:
                    end = mid
                else:
                    lo = mid + 1
        require(end > first, "gap exceeds feasible range")
        records.append((first, end - 1, q if end < len(p) else -1))
        first = end
    return np.asarray(records, dtype=np.int64)


def _certificate(p, n, s, bands):
    # Lower bound on the stored clearance for each positive by its
    # assigned band. Negatives must be off for every band.
    hi = bands[:, :, 1].astype(np.float64)
    lo = bands[:, :, 0].astype(np.float64)
    inside = float(np.min((p - hi) / s))
    outside = float(_closest(lo, n, s)[0].min())
    return min(inside, outside)


@torch.no_grad()
def fit(
    signals,
    desired,
    scale,
    *,
    reserve=0.25,
    fraction=1.0,
    minimum=0.0,
    limit=256,
    max_bytes=512 * 1024**2,
):
    """Fit the sparsest union at a specified fraction of the best training gap.

    signals is [N,2]. desired is a Boolean vector. scale is a positive
    vector in the same units as each input axis. Use CPU tensors here
    and transfer the fitted module for evaluation. fraction trades
    margin for fewer rules. A limit never silently truncates a result.

    For every positive p, some rule's two upper thresholds must lie
    below or at p. Each negative n needs at least one threshold above
    it. The normalized gap is at most min(p,n) max((p-n)/scale). At
    positive gap it is attained using one rule per positive before
    dividing slack into two reserves and the soft transition. Work is
    O(N log N) and linear storage. Witness rows index the input examples.
    """
    require(
        _tensor(signals, 2)
        and signals.size(1) == 2
        and _tensor(scale, 1)
        and scale.shape == (2,)
        and (scale > 0.0).all()
        and isinstance(desired, torch.Tensor)
        and desired.shape == (len(signals),)
        and desired.dtype == torch.bool
        and desired.any()
        and (~desired).any()
        and desired.device == scale.device == signals.device
        and signals.device.type == "cpu"
        and all(type(u) in (int, float) and math.isfinite(u) for u in (reserve, fraction, minimum))
        and 0.0 < reserve < 0.5
        and 0.0 < fraction <= 1.0
        and minimum >= 0.0
        and type(limit) is int
        and limit > 0
        and type(max_bytes) is int,
        "bad union fit",
    )
    budget = 768 * len(signals) + 4096
    require(max_bytes >= budget, "union fit exceeds work budget")
    x = signals.detach().float().double().numpy()
    s = scale.detach().double().numpy()
    require(
        np.isfinite(x).all() and np.min(s) >= 1.0e-100 and np.max(s) <= 1.0e100,
        "invalid scale or inputs after conversion",
    )
    y = desired.numpy()
    pos = _frontier(x, np.flatnonzero(y), True)
    neg = _frontier(x, np.flatnonzero(~y), False)
    p = x[pos]
    n = x[neg]
    values, indices = _closest(p, n, s)
    i = int(values.argmin())
    maximum = float(values[i])
    key = int(pos[i]), int(neg[indices[i]])
    gap = maximum * fraction
    hits = values <= minimum
    bad = torch.from_numpy(np.column_stack([pos[hits], neg[indices[hits]]])).long()
    empty = torch.empty(0, 3, dtype=torch.long)
    report = dict(
        rows=len(x),
        positive=int(y.sum()),
        low_front=len(p),
        high_front=len(n),
        maximum=maximum,
        gap=gap,
        minimum=minimum,
        fraction=fraction,
        reserve=reserve,
        memory_bound=budget,
        conflicts=len(bad),
    )
    if maximum <= minimum:
        return Fit(None, dict(report, status="infeasible"), key, bad, empty)
    if gap <= minimum:
        return Fit(None, dict(report, status="requested_gap_too_small"), key, bad, empty)
    triplets = _rules(p, n, s, gap)
    start, end, block = triplets.T
    witnesses = torch.from_numpy(
        np.column_stack([pos[start], pos[end], np.where(block >= 0, neg[block], -1)])
    ).long()
    report["required_rules"] = len(triplets)
    if len(triplets) > limit:
        return Fit(None, dict(report, status="rule_limit"), key, bad, witnesses)
    corners = np.column_stack((p[start, 0], p[end, 1]))
    raw = np.stack([corners - s * (gap * (1.0 - reserve)), corners - s * (gap * reserve)], axis=-1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        bands = raw.astype(np.float32)
        width = bands[:, :, 1] - bands[:, :, 0]
    if np.isfinite(bands).all() and np.isfinite(width).all() and (width > 0).all():
        clearance = _certificate(corners, n, s, bands)
        if clearance > 0.0:
            stored = torch.from_numpy(bands)
            return Fit(
                stored, dict(report, status="verified", clearance=clearance), key, bad, witnesses
            )
    return Fit(None, dict(report, status="needs_precision"), key, bad, witnesses)
