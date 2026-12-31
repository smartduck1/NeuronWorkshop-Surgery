"""Learn small banks of protective directions for a heterogeneous capability.

Every positive group seeks separation from the *same* counterexamples.
A single witness for a group is a direction making every group member
outscore every negative. A hidden gate can represent a union of successful
half spaces. This fits scores, not answers. Keep a separate outer test
after selecting directions, even when fitting on cross-validated scores.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .stateflow import _tensor
from .systems import finite


@dataclass(frozen=True)
class Witnesses:
    directions: torch.Tensor
    labels: torch.Tensor
    separation: torch.Tensor
    ceiling: torch.Tensor
    negative: torch.Tensor
    count: torch.Tensor


def _data(on, off, groups):
    require(
        _tensor(on, 2)
        and _tensor(off, 2)
        and on.device == off.device
        and on.size(1) == off.size(1)
        and isinstance(groups, torch.Tensor)
        and groups.shape == (len(on),)
        and groups.dtype == torch.long
        and groups.device == on.device,
        "bad positive groups or shared opponents",
    )


def _num(a):
    return type(a) in (int, float) and math.isfinite(a)


@torch.no_grad()
def separate(on, off, groups, *, steps=384, max_bytes=512 * 1024**2):
    """Batched nearest-point search between each positive hull and the negative hull.

    Use one shared negative scan per iteration. No Cartesian differences.
    separation is the observed minimum gap for the returned directions.
    ceiling is a numerical feasible distance, which may be loose. For
    small or inconclusive gaps, polarity.separate can refine a single
    witness and return the dual simplex weights.
    """
    _data(on, off, groups)
    ids, index, count = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
    n, d = on.shape
    g, m = len(ids), len(off)
    require(
        type(steps) is int
        and 1 <= steps <= 100000
        and type(max_bytes) is int
        and max_bytes >= 8 * (6 * n * d + 2 * m * d + 20 * g * d + 3 * m * g + 24 * n + 40 * g),
        "bad step count or excessive working set",
    )
    a, b = on.double(), off.double()
    point = a.new_zeros(g, d)
    point.index_add_(0, index, a)
    point = point / count[:, None] - b.mean(0)
    origin = torch.arange(n, device=a.device)

    def worst(pos):
        row = (a * pos[index]).sum(-1)
        small = a.new_full((g,), torch.inf)
        small.scatter_reduce_(0, index, row, reduce="amin")
        valid = torch.where(row == small[index], origin, n)
        picked = origin.new_full((g,), n)
        picked.scatter_reduce_(0, index, valid, reduce="amin")
        peak, other = (pos @ b.T).max(-1)
        return small - peak, picked, other, peak

    winner = a.new_full((g,), -torch.inf)
    directions = torch.zeros_like(point)
    ceiling = -winner
    for i in range(steps):
        norm = point.norm(dim=1)
        unit = point / norm[:, None].clamp_min(1.0e-16)
        gap, p, q, _ = worst(unit)
        accept = gap > winner
        directions = torch.where(accept[:, None], unit, directions)
        winner = torch.maximum(winner, gap)
        ceiling = torch.minimum(ceiling, norm)
        if i + 1 == steps:
            break
        delta = a[p] - b[q] - point
        # Roundoff can produce a slightly negative step at convergence.
        alpha = (-(point * delta).sum(-1) / delta.square().sum(-1).clamp_min(1.0e-30)).clamp(
            0.0, 1.0
        )
        point += alpha[:, None] * delta
    gap, _, _, peaks = worst(directions)
    require(
        finite(gap)
        and finite(ceiling)
        and finite(peaks)
        and (gap <= ceiling + 1.0e-7 * (1 + ceiling)).all(),
        "nonfinite or inconsistent distances",
    )
    return Witnesses(directions, ids, gap, ceiling, peaks, count)


@torch.no_grad()
def cover(active, *, required=None, limit=12):
    """Greedy witness pruning. Return explicit uncovered rows, even if impossible."""
    require(
        isinstance(active, torch.Tensor)
        and active.ndim == 2
        and min(active.shape) > 0
        and active.dtype == torch.bool
        and type(limit) is int
        and limit > 0,
        "invalid support",
    )
    n, k = active.shape
    if required is None:
        required = active.new_zeros(n)
    require(
        isinstance(required, torch.Tensor)
        and required.dtype == torch.bool
        and required.shape == (n,)
        and required.device == active.device,
        "bad priority rows",
    )
    pending = active.new_ones(n)
    chosen = []
    for _ in range(min(k, limit)):
        candidate = active & pending[:, None]
        hits = candidate.sum(0)
        urgent = (candidate & required[:, None]).sum(0)
        j = (urgent * (n + 1) + hits).argmax()
        if not int(hits[j]):
            break
        chosen.append(int(j))
        pending &= ~active[:, j]
    return chosen, pending


class Committee(nn.Module):
    """A neural union of bounded linear permission bands, no token ID input."""

    def __init__(self, weight, limits):
        super().__init__()
        require(
            _tensor(weight, 2)
            and _tensor(limits, 2)
            and weight.device == limits.device
            and limits.shape == (len(weight), 2),
            "incorrect committee geometry",
        )
        self.register_buffer("weight", weight.float().detach().contiguous().clone())
        self.register_buffer("limits", limits.float().detach().contiguous().clone())
        require(
            finite(self.weight)
            and finite(self.limits)
            and self.weight.norm(dim=1).min() > 0
            and (self.limits[:, 1] > self.limits[:, 0]).all(),
            "bad or unrepresentable permission field",
        )
        self.votes = nn.Identity()
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.numel()
            and x.is_floating_point()
            and x.device == self.weight.device
            and x.size(2) == self.weight.size(1)
            and self.weight.dtype == torch.float32,
            "bad evidence channel",
        )
        with torch.autocast(x.device.type, enabled=False):
            a, b = self.limits.unbind(1)
            response = (F.linear(x.float(), self.weight) - a) / (b - a)
            return self.votes(response.clamp(0.0, 1.0)).amax(-1, keepdim=True)


def basis(rows, *, damping=0.1):
    """Precondition a column stack of correlated learned weight directions.

    If rows is [width,features], postmultiply score columns *and* the
    weight matrix by the returned transform. For a fitted separating
    direction c, the new linear projection is rows @ transform @ c.
    """
    require(_tensor(rows, 2) and _num(damping) and 0 < damping <= 10.0, "bad basis or damping")
    _, s, v = torch.linalg.svd(rows.detach().double(), full_matrices=False)
    require(s[0] > 0, "silent basis")
    result = v.T / (s.square() + (s[0] * damping).square()).sqrt()
    require(finite(result), "invalid basis spectrum")
    return result
