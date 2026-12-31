"""Constrain many receiver rows together in an activation metric.

Use this for signs, tolerances and earlier successful drives. Use bounds.repair
for a sparse witness and a Euclidean movement budget. These are fitting tools.
Certification concerns only the input rows under the stated arithmetic.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import RidgeMap, finite
from .graft import _require


@dataclass(frozen=True)
class Solution:
    weight: torch.Tensor | None
    violations: torch.Tensor
    report: dict


def _ok(x):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and finite(x)
    )


def _box(v, y):
    z = torch.as_tensor(v, device=y.device, dtype=y.dtype)
    _require(z.ndim == 0 or z.shape == y.shape, "bound must be scalar or [cases, outputs]")
    return z.expand_as(y)


def _err(y, lo, hi):
    return torch.maximum(lo - y, y - hi).clamp_min_(0)


@torch.no_grad()
def signed(signs, minimum, maximum=math.inf):
    """0 means unconstrained. +1 or -1 requires a signed response within bounds."""
    _require(
        isinstance(signs, torch.Tensor)
        and signs.ndim == 2
        and min(signs.shape) > 0
        and not signs.is_complex()
        and ((signs == 0) | (signs == 1) | (signs == -1)).all(),
        "expected -1, 0, +1",
    )
    y = signs.double()
    lo, hi = _box(minimum, y), _box(maximum, y)
    _require(((lo >= 0) & (hi >= lo) & (lo < torch.inf)).all(), "invalid response interval")
    return (
        torch.where(y > 0, lo, torch.where(y < 0, -hi, -torch.inf)),
        torch.where(y > 0, hi, torch.where(y < 0, -lo, torch.inf)),
    )


class Bands:
    """Reuse one factored design. Measure movement in X.T X + ridge I.

    A response-metric dual update has Lipschitz constant at most one.
    For wide matrices the complement of the response operator is a small
    observation-space inverse. Never allocate a tall sample-by-sample Gram.
    """

    @torch.no_grad()
    def __init__(self, states, *, ridge=0.001, max_bytes=512 * 1024**2):
        _require(
            _ok(states) and type(max_bytes) is int and max_bytes > 0, "invalid states or workspace"
        )
        n, d = states.shape
        _require(
            8 * (states.numel() + 3 * min(n, d) ** 2) <= max_bytes,
            "factor workspace exceeds budget",
        )
        self._map = RidgeMap(
            states.double(),
            ridge,
            precision=torch.float64,
            borrowed=states.dtype != torch.float64,
            max_bytes=max_bytes,
        )
        self._complement = None
        if self._map.dual:
            self._complement = torch.cholesky_inverse(self._map.L) * ridge
            _require(finite(self._complement), "response operator overflow")

    @torch.no_grad()
    def solve(
        self, weight, lower, upper, *, clearance=0.0, tolerance=0.0, steps=256, check_every=12
    ):
        """Weight uses nn.Linear layout [outputs, features]. Stages no changes.

        Hard checks use the original storage dtype for the proposed weights
        and double precision for matrix products. Also check the production
        kernel separately. A failed search never returns a deployable weight.
        """
        m = self._map
        m.verify()
        x = m.x
        _require(
            _ok(weight)
            and weight.size(1) == x.size(1)
            and weight.device == x.device
            and all(type(i) is int and i > 0 for i in (steps, check_every))
            and all(math.isfinite(v) and v >= 0 for v in (clearance, tolerance)),
            "invalid outputs or policy",
        )
        w = weight.T.double()
        first = x @ w
        _require(finite(first), "invalid initial drive")
        lo, hi = _box(lower, first), _box(upper, first)
        _require(((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "invalid bounds")
        inset = torch.minimum(0.5 * (hi - lo), lo.new_tensor(float(clearance)))
        a = lo - first + inset
        b = hi - first - inset
        _require(((a <= b + 1e-12) & (a < torch.inf) & (b > -torch.inf)).all(), "response overflow")
        dual = torch.zeros_like(first)
        extrap = dual
        t = 1.0
        trace = []
        active = None
        stored = weight.detach().clone()

        def result(status, active):
            return Solution(
                stored if status == "accepted" else None,
                active.nonzero(),
                dict(
                    status=status,
                    trace=trace,
                    mode=m.describe()["mode"],
                    rows=len(x),
                    columns=len(weight),
                    ridge=m.ridge,
                    tolerance=tolerance,
                    clearance=clearance,
                ),
            )

        for i in range(steps + 1):
            if i % check_every == 0 or i == steps:
                if i:
                    stored = (w + m.fit(dual)).T.to(weight).contiguous()
                    if not finite(stored):
                        return result("storage_overflow", active)
                y = first if i == 0 else x @ stored.T.double()
                err = _err(y, lo, hi)
                _require(finite(err), "stored response overflow")
                active = err > tolerance
                trace.append(
                    dict(
                        step=i,
                        misses=int(active.sum()),
                        maximum=float(err.max()),
                        movement=float((stored.T.double() - w).norm()),
                    )
                )
                if not active.any():
                    return result("accepted", active)
            if i == steps:
                break
            if self._complement is not None:
                z = self._complement @ extrap
            else:
                z = extrap - x @ m._solve(x.T @ extrap)
            nxt = (z + a).clamp_min_(0.0) + (z + b).clamp_max_(0.0)
            t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
            extrap = torch.lerp(nxt, dual, (1 - t) / t2)
            t = t2
            dual = nxt
        return result("unresolved", active)
