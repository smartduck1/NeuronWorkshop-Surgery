"""Edit selected downstream coordinates while preserving registered bystanders.

For a weight W [channels,features], the observable is D @ W. Solve for a
new observable A in any receiver tool. Lift it into W with the smallest
Frobenius displacement, with optional protected readout rows B satisfying
B @ delta = 0. Test the stored dtype and the real model separately.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite
from .coupled import Proposal


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


@dataclass(frozen=True)
class Span:
    directions: torch.Tensor
    guard: torch.Tensor | None
    inverse: torch.Tensor
    rank: int
    condition: float
    _versions: tuple

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def of(cls, directions, *, protect=None, rtol=1.0e-9, max_bytes=256 * 1024**2):
        _require(
            _matrix(directions)
            and directions.size(0) <= directions.size(1)
            and (
                protect is None
                or (
                    _matrix(protect)
                    and protect.device == directions.device
                    and protect.size(1) == directions.size(1)
                )
            )
            and type(rtol) in (int, float)
            and math.isfinite(rtol)
            and 0 < rtol < 1
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid readout span",
        )
        n, d = directions.shape
        g = 0 if protect is None else len(protect)
        _require((n + g) * (d + n + g) * 8 * 8 <= max_bytes, "readout basis exceeds budget")
        a = directions.detach().double().clone()
        b = protect.detach().double().clone() if protect is not None else None
        v = a
        rank = 0
        if b is not None:
            _, s, vt = torch.linalg.svd(b, full_matrices=False)
            _require(finite(s) and finite(vt), "invalid guard SVD")
            rank = int((s > s[0] * rtol).sum())
            basis = vt[:rank]
            v = a - (a @ basis.T) @ basis
        u, s, h = torch.linalg.svd(v, full_matrices=False)
        _require(finite(s) and s[-1] > rtol * a.norm(), "lost or blocked output directions")
        inv = (h.T / s) @ u.T
        _require(finite(inv), "unstable readout lift")
        return cls(
            a,
            b,
            inv,
            rank,
            float(s[0] / s[-1]),
            tuple(t._version for t in (a, b, inv) if t is not None),
        )

    def _check(self, w):
        _require(
            _matrix(w)
            and w.device == self.directions.device
            and len(w) == self.directions.size(1)
            and self._versions
            == tuple(
                t._version for t in (self.directions, self.guard, self.inverse) if t is not None
            ),
            "changed basis or invalid operator",
        )

    @torch.no_grad()
    def observe(self, w):
        self._check(w)
        a = self.directions @ w.double()
        _require(finite(a), "readout overflow")
        return a

    @torch.no_grad()
    def lift(self, w, desired, *, target_error=1.0e-6, guard_error=1.0e-6, radius=None):
        previous = self.observe(w)
        _require(
            _matrix(desired)
            and desired.device == w.device
            and desired.shape == previous.shape
            and all(
                type(e) in (int, float) and math.isfinite(e) and e >= 0
                for e in (target_error, guard_error) + (() if radius is None else (radius,))
            ),
            "wrong requested observable or policy",
        )
        saved = w.detach().clone()
        delta = self.inverse @ (desired.double() - previous)
        candidate = (saved.double() + delta).to(w)
        info = dict(
            rank=self.rank,
            condition=self.condition,
            target_error=target_error,
            guard_error=guard_error,
        )
        if not finite(candidate):
            return Proposal(saved, None, info | dict(status="storage_overflow"))
        stored = candidate.double() - saved.double()
        err = float((self.observe(candidate) - desired.double()).abs().max())
        leak = float((self.guard @ stored).abs().max()) if self.guard is not None else 0.0
        displacement = float(stored.norm())
        _require(
            all(math.isfinite(v) for v in (err, leak, displacement)),
            "nonfinite readout or movement",
        )
        status = "accepted"
        if err > target_error:
            status = "target_drift"
        elif leak > guard_error:
            status = "guard_drift"
        elif radius is not None and displacement > radius:
            status = "radius"
        return Proposal(
            saved,
            candidate if status == "accepted" else None,
            info | dict(status=status, error=err, leak=leak, movement=displacement),
        )
