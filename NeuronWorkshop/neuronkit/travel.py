"""Localize loss of a stored reader along a measured hidden-state change.

Use real, identity-aligned states from two runs. The interpolation is
mathematical. It is not a claim that the network visits every point.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .bands import _ok, _box
from .systems import finite


@dataclass(frozen=True)
class Window:
    lower: torch.Tensor
    upper: torch.Tensor
    enter: torch.Tensor
    exit: torch.Tensor
    initial: torch.Tensor
    final: torch.Tensor
    slack: torch.Tensor
    radius: torch.Tensor
    worst: torch.Tensor

    def covers(self, a=0.0, b=1.0):
        """Which cases meet every response bound along [a,b]?"""
        _require(
            all(type(t) in (int, float) and math.isfinite(t) for t in (a, b)) and a <= b,
            "bad interval",
        )
        return (self.lower <= a) & (self.upper >= b)


@torch.no_grad()
def interval(weight, start, end, lower, upper, *, radius=0.0, basis=None, max_bytes=512 * 1024**2):
    """For each pair, intersect drive constraints for all output channels.

    X(t) = start + t*(end - start) + perturbation. Radius bounds the
    Euclidean norm of perturbation or, with basis [axes, features], its
    coefficients in that basis. The robust interval uses the support
    function of that ball. A scalar or one radius per row is accepted.
    Bound the nominal linear response only. The arithmetic is float64.
    Verify endpoints in the actual model. No full-network guarantee.
    """
    _require(
        all(_ok(t) for t in (weight, start, end))
        and start.shape == end.shape
        and start.size(1) == weight.size(1)
        and weight.device == start.device == end.device
        and (
            basis is None
            or (_ok(basis) and basis.size(1) == weight.size(1) and basis.device == weight.device)
        ),
        "wrong state or basis geometry",
    )
    n, d = start.shape
    p = len(weight)
    q = 0 if basis is None else len(basis)
    need = 8 * (2 * n * d + weight.numel() + q * (d + p) + n * (26 * p + 14))
    _require(type(max_bytes) is int and need <= max_bytes, "response workspace exceeds budget")
    W = weight.double()
    a = start.double() @ W.T
    b = end.double() @ W.T
    slope = b - a
    _require(finite(a) and finite(b) and finite(slope), "response overflow")
    lo, hi = _box(lower, a), _box(upper, a)
    _require(((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "invalid drive bounds")
    r = torch.as_tensor(radius, device=W.device, dtype=torch.double)
    _require(r.shape in ((), (n,)) and finite(r) and r.min() >= 0, "invalid radius")
    scale = (W if basis is None else W @ basis.double().T).norm(dim=1)
    _require(finite(scale), "bad sensitivity")
    margin = torch.minimum(a.minimum(b) - lo, hi - a.maximum(b))
    size = r.expand(n, 1) if r.ndim == 0 else r[:, None]
    cost = size * scale
    _require(finite(cost), "support function overflow")
    slack = margin - cost
    low = lo + cost
    high = hi - cost
    fixed = slope == 0
    idle = fixed & (a >= low) & (a <= high)
    s = torch.where(fixed, 1.0, slope)
    t = (low - a) / s
    u = (high - a) / s
    L = torch.where(idle, -torch.inf, torch.where(fixed | (low > high), torch.inf, t.minimum(u)))
    H = torch.where(idle, torch.inf, torch.where(fixed | (low > high), -torch.inf, t.maximum(u)))
    # Anchor endpoints to their directly evaluated drives on a tied boundary.
    for x, i in ((a, 0.0), (b, 1.0)):
        ok = (x >= low) & (x <= high)
        L = torch.where(ok, L.clamp_max(i), L)
        H = torch.where(ok, H.clamp_min(i), H)
    first, ia = L.max(1)
    last, ib = H.min(1)
    positive = scale > 0
    max_radius = torch.where(
        positive,
        margin / torch.where(positive, scale, 1.0),
        torch.where(margin >= 0, torch.inf, -torch.inf),
    )
    extent, worst = max_radius.min(1)
    return Window(
        first,
        last,
        ia,
        ib,
        ((a >= low) & (a <= high)).all(1),
        ((b >= low) & (b <= high)).all(1),
        slack.amin(1),
        extent,
        worst,
    )
