"""Learn selective agreement without rotating, deleting or retraining the earlier bank.

Given separate orthonormal frames U and V, P=U.T@V is their cross Gram
matrix. Every contraction C can be realized as U.T@V_new in a big enough
space. Build V_new=U C + Q sqrt(I-C.T C), where Q is orthogonal to U
and comes from the original incoming span. A limit below one keeps a
recoverable private component. If there are no private axes, prepare the
pair first with principal_frame.separate and explicit reserve directions.

Signed overlap of any normalized pair of writes is linear in C. This
makes the simultaneous squared hinge problem convex before quantization.
No directional agreement proves that the model gave a better answer.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .object_store import require
from .systems import finite
from .principal_frame import _basis, _double, _inverse, Split


def _svclip(x, cap):
    l, s, r = torch.linalg.svd(x, full_matrices=False)
    return (l * s.clamp_max(cap)) @ r


def _matrix_root(m, inverse=False):
    w, u = torch.linalg.eigh((m + m.T) * 0.5)
    require(float(w.min()) > 1.0e-12, "supply a reserve via principal_frame.separate")
    return (u * (w.rsqrt() if inverse else w.sqrt())) @ u.T


@dataclass(frozen=True)
class Agreement:
    projection: torch.Tensor
    predicted: torch.Tensor
    report: dict


class CrossGram:
    """A CPU design for earlier and incoming [width,channels] matrices."""

    @torch.no_grad()
    def __init__(self, earlier, incoming, *, tolerance=1.0e-8, max_bytes=512 * 1024**2):
        require(
            _double(earlier)
            and _double(incoming)
            and earlier.size(0) == incoming.size(0)
            and type(tolerance) in (int, float)
            and 1.0e-12 <= tolerance <= 1.0e-4
            and type(max_bytes) is int,
            "incompatible column banks",
        )
        d = earlier.size(0)
        q = earlier.size(1) + incoming.size(1)
        self.storage = incoming.dtype
        self.budget = max_bytes
        self.base_bytes = 8 * (28 * d * q + 24 * q * q)
        require(self.base_bytes <= max_bytes, "subspace design exceeds budget")
        self.before = earlier.detach().to(dtype=torch.double, copy=True)
        self.after = incoming.detach().to(dtype=torch.double, copy=True)
        self.U = _basis(self.before, tolerance)
        self.V = _basis(self.after, tolerance)
        self.original = self.U.T @ self.V
        a, b = self.original.shape
        require(a + b <= d, "insufficient hidden width")
        self.ident = torch.eye(b, dtype=torch.double)
        self.Q = (self.V - self.U @ self.original) @ _matrix_root(
            self.ident - self.original.T @ self.original, inverse=True
        )
        require(
            float((self.Q.T @ self.Q - self.ident).abs().max()) < 1.0e-6
            and float((self.U.T @ self.Q).abs().max()) < 1.0e-6,
            "unresolvable occupied basis",
        )
        self.A = self.U.T @ self.before
        self.B = self.V.T @ self.after
        self.tolerance = tolerance

    def _match(self, c):
        require(_double(c) and c.shape == self.original.shape, "bad cross coordinates")
        return c.double()

    @torch.no_grad()
    def activity(self, earlier, incoming):
        require(
            _double(earlier)
            and _double(incoming)
            and len(earlier) == len(incoming)
            and earlier.size(1) == self.A.size(1)
            and incoming.size(1) == self.B.size(1),
            "expected aligned activity rows",
        )
        require(
            self.base_bytes + 64 * (earlier.numel() + incoming.numel()) <= self.budget,
            "activity exceeds budget",
        )
        x = earlier.double() @ self.A.T
        y = incoming.double() @ self.B.T
        a, b = x.norm(dim=1), y.norm(dim=1)
        mask = (a > 1.0e-12) & (b > 1.0e-12)
        require(bool(mask.any()) and all(finite(z) for z in (a, b)), "no finite active pairs")
        return mask, x[mask] / a[mask, None], y[mask] / b[mask, None]

    @torch.no_grad()
    def fit(
        self,
        earlier,
        incoming,
        minimum,
        *,
        weight=None,
        anchor=0.01,
        limit=0.99,
        steps=160,
        tolerance=1.0e-7,
    ):
        """Supply one target cosine and optional importance per example.

        Inactive pairs are excluded. Predict zeros for them, which is a
        convention and never evidence of a successful angle. The returned
        numeric dual gap bounds optimization error in the continuous
        objective, subject to ordinary floating-point roundoff.
        """
        keep, x, y = self.activity(earlier, incoming)
        n = len(keep)

        def vector(v):
            return (
                isinstance(v, torch.Tensor)
                and v.device.type == "cpu"
                and v.shape == (n,)
                and v.is_floating_point()
                and finite(v)
            )

        require(
            vector(minimum)
            and minimum.abs().max() <= 1.0
            and (weight is None or (vector(weight) and weight.min() >= 0.0))
            and type(anchor) in (int, float)
            and 0.0 < anchor <= 1.0e6
            and type(limit) in (int, float)
            and 0.0 < limit < 1.0
            and type(steps) is int
            and 0 < steps <= 100000
            and type(tolerance) in (int, float)
            and 0.0 < tolerance <= 1.0,
            "bad alignment objectives",
        )
        require(
            self.base_bytes + 64 * (earlier.numel() + incoming.numel() + n * 6) <= self.budget,
            "insufficient alignment budget",
        )
        goal = minimum[keep].double()
        mass = torch.ones_like(goal) if weight is None else weight[keep].double()
        require(float(mass.sum()) > 0.0 and finite(mass.sum()), "empty protection")
        mass /= mass.sum()
        start = self.original

        def val(c):
            s = ((x @ c) * y).sum(1)
            h = (goal - s).clamp_min(0.0)
            r = c - start
            return (
                s,
                0.5 * ((h.square() * mass).sum() + anchor * r.square().sum()),
                anchor * r - (x.T @ (y * (mass * h)[:, None])),
            )

        c = best = _svclip(start, limit)
        pred, loss, g = val(c)
        minimum_loss = float(loss)
        lo = 0.0
        last = minimum_loss
        time = 1.0
        candidate = c
        # A unit-norm outer product bounds each per-example Lipschitz
        # term by 1. Backtrack to find the smaller local curvature.
        scale = anchor + 1.0
        for it in range(steps):
            p, f, grad = val(candidate)
            scale = max(anchor, scale * 0.8)
            for _ in range(64):
                trial = _svclip(candidate - grad / scale, limit)
                d = trial - candidate
                scores, z, u = val(trial)
                if z <= f + (d * grad).sum() + 0.5 * scale * d.square().sum() + 1.0e-15:
                    break
                scale *= 2.0
            else:
                raise ValueError("step search failed")
            # Minimize the linearized function on a spectral-norm ball.
            lower = float(z - (u * trial).sum() - limit * torch.linalg.svdvals(u).sum())
            lo = max(lo, lower)
            if float(z) < minimum_loss:
                best = trial
                minimum_loss = float(z)
            if minimum_loss - lo <= tolerance:
                break
            new_time = (1.0 + math.sqrt(1.0 + 4.0 * time * time)) * 0.5
            candidate = trial + ((time - 1.0) / new_time) * (trial - c)
            c = trial
            time = new_time
        require(finite(best) and lo <= minimum_loss + 1.0e-8, "inconsistent angular objective")
        s, loss, _ = val(best)
        result = mass.new_zeros(n)
        result[keep] = s
        before = ((x @ start) * y).sum(1)
        return Agreement(
            best,
            result,
            dict(
                active=len(x),
                iterations=it + 1,
                initial_loss=last,
                loss=minimum_loss,
                duality_gap=max(0.0, minimum_loss - lo),
                passes_before=int((before >= goal).sum()),
                passes=int((s >= goal).sum()),
                increased=int((s > before).sum()),
                max_singular=float(torch.linalg.svdvals(best)[0]),
                before_mean=float(before.mean()),
                after_mean=float(s.mean()),
            ),
        )

    @torch.no_grad()
    def realize(self, projection, *, storage=None, distortion=0.005):
        """Convert the selected coordinates to the physical incoming columns."""
        v = self._match(projection)
        fmt = storage or self.storage
        require(
            fmt in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
            and type(distortion) in (int, float)
            and 0.0 < distortion < 1.0,
            "bad storage",
        )
        private = _matrix_root(self.ident - v.T @ v)
        proposed = self.U @ v + self.Q @ private
        weight = (proposed @ self.B).to(fmt)
        require(finite(weight), "overflowed projection")
        z = weight.double()
        require(
            bool(((self.after.norm(dim=0) == 0.0) == (z.norm(dim=0) == 0.0)).all()),
            "a channel changed connectivity",
        )
        same = self.after.T @ self.after
        error = float((z.T @ z - same).norm() / same.norm())
        require(math.isfinite(error) and error <= distortion, "excessive Gram distortion")
        # Keep the orientation fixed for comparing predicted and realized
        # cross terms. Use the physical subspace for actual readback.
        discrepancy = float((self.U.T @ z - v @ self.B).norm() / self.after.norm())
        require(math.isfinite(discrepancy) and discrepancy <= distortion, "cross terms distorted")
        frame, s, _ = torch.linalg.svd(z, full_matrices=False)
        k = self.B.size(0)
        require(s[k - 1] > s[0] * self.tolerance, "channel collapse")
        basis = frame[:, :k].contiguous()
        err = float((z - basis @ (basis.T @ z)).norm() / z.norm())
        require(err <= distortion, "new independent rounding component")
        inv, noise = _inverse(self.U, basis, self.tolerance)
        return Split(
            weight,
            self.U.clone(),
            basis,
            inv,
            dict(
                earlier_rank=self.A.size(0),
                incoming_rank=k,
                noise_gain=noise,
                distortion=error,
                cross_error=discrepancy,
                rounding=err,
                travel=float((z - self.after).norm() / self.after.norm()),
                maximum_cosine=float(torch.linalg.svdvals(self.U.T @ basis)[0]),
            ),
        )
