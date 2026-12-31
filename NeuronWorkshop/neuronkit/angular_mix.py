"""Identify competing writes for which positive scaling cannot protect both.

For two pre-normalization vectors u (earlier) and v (incoming), form
p=<u,v>/||v||² and r=||u-p*v||/||v||. Ask how much of v the sum
u+s*v needs to retain a specified projection and angular agreement
with *each* source. Restrict s to a compact positive range. This is
local geometry, not evidence about downstream answers. Near a boundary,
remeasure directly in storage. A silent source has no angle to protect.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite


def _valid(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.is_floating_point()
        and finite(x)
    )


def _pos(x):
    return type(x) in (float, int) and 0.0 < x and math.isfinite(x)


def _box(floor, ceiling):
    require(_pos(floor) and _pos(ceiling) and 1.0 <= floor <= ceiling <= 1.0e4, "bad gain range")


@dataclass(frozen=True)
class Band:
    lower: torch.Tensor
    upper: torch.Tensor

    def accepts(self, gain):
        require(
            _valid(self.lower)
            and _valid(self.upper)
            and _valid(gain)
            and self.lower.ndim == 1
            and self.lower.shape == self.upper.shape == gain.shape,
            "missing or invalid gain band",
        )
        return (gain >= self.lower) & (gain <= self.upper)

    def blocked(self):
        return self.lower > self.upper


@dataclass(frozen=True)
class Pair:
    p: torch.Tensor
    r: torch.Tensor
    earlier: torch.Tensor
    incoming: torch.Tensor

    def validate(self):
        require(
            all(_valid(z) for z in (self.p, self.r))
            and self.p.ndim == 1
            and self.r.shape == self.p.shape
            and self.p.dtype == self.r.dtype == torch.double
            and self.p.abs().max() < 1.0e40
            and self.r.max() < 1.0e40
            and bool((self.r >= 0.0).all())
            and all(
                isinstance(b, torch.Tensor)
                and b.device.type == "cpu"
                and b.dtype == torch.bool
                and b.shape == self.p.shape
                for b in (self.earlier, self.incoming)
            ),
            "invalid response geometry",
        )
        active = self.p.abs() + self.r > 0.0
        require(
            bool((active == (self.earlier & self.incoming)).all()),
            "unmatched geometry and activity",
        )
        return self

    def gain(self, tangent, support, *, minimum=1.0, maximum=8.0):
        _box(minimum, maximum)
        self.validate()
        require(
            _pos(tangent) and _pos(support) and 1.0e-6 <= tangent <= 1.0e6 and support <= 1.0e6,
            "bad gain policy",
        )
        target = torch.div(self.r, torch.full_like(self.r, tangent)).clamp_min(support) - self.p
        return torch.where(self.incoming, target.clamp(minimum, maximum), minimum)

    def band(
        self,
        *,
        earlier_tangent,
        incoming_tangent,
        earlier_support=0.2,
        incoming_support=0.5,
        minimum=1.0,
        maximum=8.0,
    ):
        """Protect projections of at least a fraction of each original write.

        Both tangents refer to half-angles in (0, pi/2). An empty band
        means this one positive scalar cannot meet every specified bound.
        It does not rule out another channel, rotation or changed wiring.
        """
        _box(minimum, maximum)
        self.validate()
        require(
            all(_pos(t) and 1.0e-6 <= t <= 1.0e6 for t in (earlier_tangent, incoming_tangent))
            and _pos(earlier_support)
            and _pos(incoming_support)
            and earlier_support <= 1.0
            and incoming_support <= 1.0e6,
            "bad angular bounds",
        )
        p = self.p
        r = self.r
        q = p.square() + r.square()
        lower = torch.full_like(p, minimum)
        upper = torch.full_like(p, maximum)
        # In the frame of v the parallel and orthogonal components of
        # u+s*v are p+s and r. In the frame of u they are proportional
        # to q+s*p and s*r in a common scale.
        new = (r / incoming_tangent).clamp_min(incoming_support) - p
        lower = torch.where(self.incoming, new.clamp_min(minimum), lower)
        for denom, numer in ((r / earlier_tangent - p, q), (-p, q * (1.0 - earlier_support))):
            restrict = (denom > 0.0) & self.earlier & self.incoming
            ratio = numer / torch.where(restrict, denom, 1.0)
            upper = torch.where(restrict & (ratio < upper), ratio, upper)
        require(finite(lower) and finite(upper), "invalid scale bounds")
        return Band(lower, upper)


@torch.no_grad()
def measure(earlier, incoming, *, threshold=1.0e-12, max_bytes=512 * 1024**2):
    """Measure CPU [rows,width] signal pairs directly in float64."""
    a, b = earlier, incoming
    require(
        _valid(a)
        and _valid(b)
        and a.ndim == 2
        and a.shape == b.shape
        and type(threshold) in (float, int)
        and math.isfinite(threshold)
        and threshold >= 0.0
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid paired writes",
    )
    n, d = a.shape
    chunk = (max_bytes - 128 * n) // (8 * d * 6 + 256)
    require(chunk >= 1, "need space for paired moments")
    p = torch.empty(n, dtype=torch.float64)
    r = torch.empty_like(p)
    left = torch.empty(n, dtype=torch.bool)
    right = torch.empty_like(left)
    for i in range(0, n, chunk):
        s = slice(i, i + chunk)
        u, v = a[s].double(), b[s].double()
        lu, lv = u.norm(dim=1), v.norm(dim=1)
        require(finite(lu) and finite(lv), "overflowed writes")
        left[s], right[s] = lu > threshold, lv > threshold
        both = left[s] & right[s]
        scale = torch.where(both, lv, 1.0)[:, None]
        x = torch.where(both[:, None], u / scale, 0.0)
        y = torch.where(both[:, None], v / scale, 0.0)
        p[s] = (x * y).sum(1)
        r[s] = (x - p[s, None] * y).norm(dim=1)
    return Pair(p, r, left, right).validate()
