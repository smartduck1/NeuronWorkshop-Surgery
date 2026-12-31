"""Find the same causal route across repeats before changing a weight.

Evaluate one channel at a time, keeping all other channels untouched. For
each task take the weakest measured margin at every knot, including every
required layout. A route needs a consecutive run of successful knots in
every repeat. No joining separated islands or averaging away a failed
layout. This is a hypothesis generator. The interval interior, simultaneous
edits and behavior under fresh inputs still need independent verification.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .response import _data
from .systems import finite


@dataclass(frozen=True)
class Routes:
    group: torch.Tensor
    channel: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    threshold: torch.Tensor
    bottleneck: torch.Tensor
    possible: torch.Tensor
    cost: torch.Tensor
    repeats: torch.Tensor

    def selected(self):
        """Per visit, in input order. Reject unresolved cases, never index -1."""
        _require((self.channel >= 0).all(), "missing robust route")
        i = self.group
        c = self.channel[i]
        return c, self.lower[i, c], self.upper[i, c]


@torch.no_grad()
def choose(
    grid,
    curves,
    observed,
    group,
    *,
    minimum=1.0,
    floor=None,
    inset=0.0,
    scale=None,
    allowed=None,
    expected=None,
    max_bytes=256 * 1024**2,
):
    """Rank measured channels by their largest required change over repeats.

    grid [K] increasing stored interventions. curves [channels,K,visits]
    measures signed score. observed [visits,channels] gives the original
    drive. group [visits] indexes consecutive groups starting at zero.
    expected [groups] may require exact repeat counts. The caller must
    verify the identities and alignment of repeats. scale [visits,channels]
    converts an absolute drive difference to movement cost by division.
    allowed [groups,channels] can forbid a path.

    By default missing minimum means unresolved. A caller can explicitly
    request fallback to a lower floor. In this case, per task, retain 80%
    of the best robust two-knot margin if that would be below minimum,
    bounded from below by floor. Always inspect threshold. Each proposed
    interval lies inside the measured grid and has at least inset of space
    on both sides. Memory allowance is an estimate for the scan tensors.
    """
    _require(
        _data(grid)
        and _data(curves)
        and _data(observed)
        and grid.ndim == 1
        and len(grid) >= 2
        and (grid[1:] > grid[:-1]).all()
        and curves.ndim == 3
        and curves.size(1) == len(grid)
        and observed.shape == (curves.size(2), curves.size(0))
        and min(observed.shape) > 0
        and isinstance(group, torch.Tensor)
        and group.dtype == torch.long
        and group.shape == (len(observed),)
        and group.min() >= 0
        and group.max() < len(group)
        and all(a.device == grid.device for a in (curves, observed, group)),
        "incompatible or nonfinite route data",
    )
    _require(
        all(
            type(a) in (float, int) and math.isfinite(a) and a >= 0
            for a in (minimum, inset) + (() if floor is None else (floor,))
        )
        and (floor is None or floor <= minimum)
        and type(max_bytes) is int
        and max_bytes >= curves.numel() * 192,
        "invalid thresholds or budget",
    )
    g = group.detach().clone()
    device = g.device
    n = int(g.max()) + 1
    counts = g.bincount(minlength=n)
    _require(
        (counts > 0).all()
        and (
            expected is None
            or (
                isinstance(expected, torch.Tensor)
                and expected.device == device
                and expected.dtype == torch.long
                and torch.equal(expected, counts)
            )
        ),
        "repeat count mismatch",
    )
    c, k, v = curves.shape
    if scale is None:
        scale = torch.ones_like(observed)
    _require(
        _data(scale)
        and scale.device == device
        and scale.shape == observed.shape
        and scale.min() > 0,
        "invalid movement scale",
    )
    if allowed is None:
        allowed = torch.ones((n, c), dtype=torch.bool, device=device)
    _require(
        isinstance(allowed, torch.Tensor)
        and allowed.dtype == torch.bool
        and allowed.shape == (n, c)
        and allowed.device == device,
        "invalid allowed routes",
    )

    def reduce(a, low):
        init = torch.inf if low else -torch.inf
        dest = torch.full((n,) + tuple(a.shape[1:]), init, dtype=torch.double, device=device)
        ix = g.view((-1,) + (1,) * (a.ndim - 1)).expand_as(a)
        return dest.scatter_reduce_(
            0, ix, a.double(), reduce="amin" if low else "amax", include_self=True
        )

    weak = reduce(curves.permute(2, 0, 1), True)
    bottleneck = torch.minimum(weak[:, :, 1:], weak[:, :, :-1]).amax(2)
    target = weak.new_full((n,), float(minimum))
    if floor is not None:
        best = bottleneck.masked_fill(~allowed, -torch.inf).amax(1)
        target = torch.minimum(target, (0.8 * best).clamp_min(float(floor)))
    x = grid.double()[None, None, :]
    ok = weak >= target[:, None, None]
    pre = torch.zeros_like(ok[:, :, :1])
    start = ok & ~torch.cat([pre, ok[:, :, :-1]], 2)
    end = ok & ~torch.cat([ok[:, :, 1:], pre], 2)
    left = torch.where(start, x, -torch.inf).cummax(2).values
    right = torch.where(end, x, torch.inf).flip(2).cummin(2).values.flip(2)
    a, b = left + inset, right - inset
    valid = ok & (right > left) & (a <= b) & allowed[:, :, None]
    a = torch.where(valid, a, 0.0)
    b = torch.where(valid, b, 0.0)
    u = observed.double()[:, :, None]
    movement = torch.maximum(a[g] - u, u - b[g]).clamp_min(0.0) / scale.double()[:, :, None]
    _require(finite(movement), "movement overflow")
    cost = reduce(movement, False).masked_fill(~valid, torch.inf)
    distance, index = cost.min(2)
    idx = index[:, :, None]
    lo, hi = [values.gather(2, idx).squeeze(2) for values in (a, b)]
    possible = torch.isfinite(distance)
    best, channel = distance.min(1)
    channel = channel.masked_fill(~torch.isfinite(best), -1)
    return Routes(g, channel, lo, hi, target, bottleneck, possible, distance, counts)
