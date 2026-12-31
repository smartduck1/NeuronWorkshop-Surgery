"""Fit an event reader over whole trials using two ordered thresholds.

For a successful trial, every requested event must choose the right
category. Its clock and category lead must both reach the high edges of
their activation bands. Every other position must lie below at least one
low edge. Each positive caps the feasible rectangle. Each negative removes
a prefix rectangle from it. Keep just the outer boundary of their union
and search the resulting signed rectangles using gain_surface. Retain
case IDs and recheck the winning conditions from uncompressed evidence.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from . import gain_surface as grid
from .object_store import require
from .phase_intervals import _cpu, _dense


def _edges(bands, positive):
    require(
        _cpu(bands) and bands.ndim == 2 and bands.size(1) == 2 and len(bands) > 0,
        "invalid transition bands",
    )
    v = bands.detach().double().numpy()
    require(
        np.isfinite(v).all()
        and (v[:, 0] < v[:, 1]).all()
        and (v[1:] >= v[:-1]).all()
        and (not positive or v[0, 0] >= 0.0),
        "clock and lead bands must be ordered and finite",
    )
    return v


def _rectangles(c, s, ok, live, g, n, x, y, weights):
    # The prefix for each trial is intersected with every positive.
    def extent(axis, signal):
        stop = np.full(n, len(axis), np.int64)
        high = np.searchsorted(axis[:, 1].copy(), signal[live], side="right")
        np.minimum.at(stop, g[live], high)
        stop[g[live & ~ok]] = 0
        low = np.searchsorted(axis[:, 0].copy(), signal[~live], side="left")
        return stop, np.minimum(stop[g[~live]], low)

    wx, a = extent(x, c)
    hy, b = extent(y, s)
    group = g[~live]
    # Nonincreasing width per trial. A rectangle only removes area
    # above the greatest height encountered so far. Pair the upper and
    # lower corners with opposite signs to remove the entire strip.
    useful = (a > 0) & (b > 0)
    if not useful.any():
        return wx, hy, weights.copy()
    a, b, group = a[useful], b[useful], group[useful]
    order = np.lexsort((-b, -a, group))
    a, b, group = a[order], b[order], group[order]
    offset = group * (len(y) + 1)
    heights = np.maximum.accumulate(b + offset)
    prior = np.zeros_like(b)
    prior[1:] = np.maximum(0, heights[:-1] - offset[1:])
    take = b > prior
    above = weights[group[take]]
    return (
        np.concatenate((wx, a[take], a[take])),
        np.concatenate((hy, b[take], prior[take])),
        np.concatenate((weights, -above, above)),
    )


@dataclass(frozen=True)
class Choice:
    index: tuple
    bands: torch.Tensor
    passing: torch.Tensor
    failures: torch.Tensor
    report: dict


@torch.no_grad()
def select(
    clock,
    phase,
    labels,
    group,
    clocks,
    leads,
    *,
    priority=None,
    protected=None,
    method="auto",
    compiled=False,
    max_bytes=512 * 1024**2,
):
    """Select from two [settings,2] tables with increasing low and high edges.

    clock is one score per event and phase gives category scores per event.
    An int64 label of -1 indicates inactivity. Trial IDs start at zero.
    Maximize protected trials first, then nonnegative integer credit. Ties
    favor earliest indices. Infeasible protection appears as breaches.
    Scoring uses inequalities in float64. Materialize rounded tables before
    calling and run the stored network afterwards to check numerical effects.
    """
    require(
        method in ("auto", "tree", "table", "compact")
        and type(compiled) is bool
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid search settings",
    )
    require(
        _cpu(clock)
        and _cpu(phase)
        and _cpu(labels, dtype=torch.long)
        and clock.ndim == 1
        and len(clock) > 0
        and phase.ndim == 2
        and len(phase) == len(clock)
        and phase.size(1) >= 2
        and labels.shape == clock.shape
        and _cpu(clocks)
        and _cpu(leads)
        and clocks.ndim == leads.ndim == 2
        and clocks.size(1) == leads.size(1) == 2,
        "need CPU time, phase and event tables",
    )
    cost = 24 * phase.numel() + 1296 * len(clock) + 112 * len(clocks) + 256 * len(leads) + 8192
    require(
        cost <= max_bytes and len(clock) * (1 + len(leads)) < 1 << 60, "phase search exceeds budget"
    )
    x = _edges(clocks, False)
    y = _edges(leads, True)
    n = _dense(group, len(clock))
    weight = torch.ones(n, dtype=torch.long) if priority is None else priority
    hard = torch.zeros(n, dtype=torch.bool) if protected is None else protected
    require(
        _cpu(weight, dtype=torch.long)
        and _cpu(hard, dtype=torch.bool)
        and weight.shape == hard.shape == (n,)
        and int(weight.min()) >= 0
        and int(weight.max()) * n < 1 << 56,
        "invalid priorities",
    )
    unit = int(weight.sum()) + 1
    require((unit + int(weight.max())) * (n + 2 * len(clock)) < 1 << 58, "excessive score range")
    points = weight + unit * hard.long()
    require(
        int(labels.min()) >= -1
        and int(labels.max()) < phase.size(1)
        and bool(torch.isfinite(clock).all() & torch.isfinite(phase).all()),
        "invalid phases or labels",
    )
    top, index = phase.double().topk(2, dim=1)
    gap = top[:, 0] - top[:, 1]
    require(bool(torch.isfinite(gap).all()), "phase lead overflow")
    good = labels == index[:, 0]
    on = labels >= 0
    w, h, value = _rectangles(
        clock.detach().double().numpy(),
        gap.numpy(),
        good.numpy(),
        on.numpy(),
        group.numpy(),
        n,
        x,
        y,
        points.numpy(),
    )
    solver = grid._kernels()[1] if compiled else grid._sweep
    chosen, best = grid._route(
        w, h, value, len(x), len(y), method, compiled, solver, max_bytes - cost
    )
    a, b, score, steps = map(int, best)
    bands = torch.tensor(np.stack([x[a], y[b]]))
    high = (clock.double() >= bands[0, 1]) & (gap >= bands[1, 1]) & good
    low = (clock.double() <= bands[0, 0]) | (gap <= bands[1, 0])
    fail = ~torch.where(on, high, low)
    passing = torch.bincount(group[fail], minlength=n) == 0
    require(int(points[passing].sum()) == score, "independent event scoring disagrees")
    report = dict(
        events=len(clock),
        trials=n,
        passed=int(passing.sum()),
        protected=int(hard.sum()),
        breaches=int((hard & ~passing).sum()),
        credit=int(weight[passing].sum()),
        score=score,
        choices=len(x) * len(y),
        method=chosen,
        rectangles=int(((w > 0) & (h > 0)).sum()),
        positions=steps + 1,
        missed=int((on & fail).sum()),
        extra=int((~on & fail).sum()),
    )
    return Choice((a, b), bands, passing, fail, report)
