"""Keep one write matrix fixed and separate an overlapping incoming span.

Rotate in the canonical two-planes of their principal angles. Within
each plane the angle changes only as far as needed to reach a requested
minimum. Preserve the incoming Gram matrix before storage, including
linearly dependent columns. Truly shared directions may require extra
axes. Supply learned directions for these explicitly. No random fallback.

The readout estimates the two *writes* from a sum in their joint span.
Individual neuron values in a rank-deficient bank cannot be recovered
from its write alone. Background residuals, noise and normalization
still matter. Test the new matrix with the entire network before use.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite
from . import steer


def _double(m):
    return (
        isinstance(m, torch.Tensor)
        and m.device.type == "cpu"
        and m.layout == torch.strided
        and m.is_floating_point()
        and m.ndim == 2
        and min(m.shape) > 0
        and finite(m)
    )


def _basis(w, tolerance):
    u, s, _ = torch.linalg.svd(w.double(), full_matrices=False)
    require(finite(s) and float(s[0]) > 0.0, "zero output space")
    rank = int((s > s[0] * tolerance).sum())
    require(rank > 0, "empty effective basis")
    return u[:, :rank].contiguous()


def _inverse(a, b, threshold):
    bank = torch.cat([a, b], dim=1)
    u, s, vt = torch.linalg.svd(bank, full_matrices=False)
    require(bool(s[-1] > s[0] * threshold), "signals are still inseparable after rounding")
    return (vt.T / s) @ u.T, float(1.0 / s[-1])


@dataclass(frozen=True)
class Readout:
    earlier: torch.Tensor
    incoming: torch.Tensor
    remainder: torch.Tensor


@dataclass(frozen=True)
class Split:
    weight: torch.Tensor
    earlier: torch.Tensor
    incoming: torch.Tensor
    inverse: torch.Tensor
    report: dict

    def read(self, y, *, max_bytes=512 * 1024**2):
        """Resolve a batch of [rows,hidden] sums in stored coordinates."""
        a, b, e = self.earlier, self.incoming, self.inverse
        require(
            all(_double(v) for v in (y, a, b, e))
            and a.shape[0] == b.shape[0] == y.shape[1]
            and e.shape == (a.shape[1] + b.shape[1], y.shape[1])
            and a.dtype == b.dtype == e.dtype == torch.double
            and type(max_bytes) is int
            and max_bytes >= 64 * y.numel(),
            "invalid readout or budget",
        )
        z = y.double()
        coeff = z @ e.T
        k = a.size(1)
        old = coeff[:, :k] @ a.T
        new = coeff[:, k:] @ b.T
        remaining = (z - old) - new
        require(all(finite(t) for t in (old, new, remaining)), "overflow extracting contributions")
        return Readout(old, new, remaining)


def _fresh(part, avoid, tolerance):
    # The supplied directions choose how to resolve exactly shared axes.
    v = part - (part @ avoid.T) @ avoid
    singular = torch.linalg.svdvals(v)
    require(
        singular[-1] > max(float(singular[0]), float(part.norm(dim=1).max())) * tolerance,
        "supplied directions lack independent reserve",
    )
    return steer.frame(part, avoid=avoid)


@torch.no_grad()
def separate(
    earlier,
    incoming,
    minimum,
    *,
    reserve=None,
    tolerance=1.0e-8,
    storage=None,
    distortion=0.005,
    slack=0.002,
    max_bytes=512 * 1024**2,
):
    """Enforce a minimum principal angle in radians on CPU.

    A and B have shape [hidden,channels]. tolerance controls effective
    input rank. Reserve, when needed, is [hidden,directions]. Reject
    nearly singular outputs or excessive storage distortion. Report the
    measured maximum cosine including any rank loss from rounding.
    """
    require(
        _double(earlier)
        and _double(incoming)
        and earlier.size(0) == incoming.size(0)
        and type(minimum) in (int, float)
        and 0.0 < minimum <= math.pi / 2
        and type(tolerance) in (float, int)
        and 1.0e-13 <= tolerance <= 1.0e-3
        and type(slack) in (float, int)
        and 0.0 <= slack <= 0.1
        and type(distortion) in (float, int)
        and 0.0 < distortion < 1.0,
        "invalid weights or angle request",
    )
    d = earlier.size(0)
    k = earlier.size(1) + incoming.size(1)
    require(reserve is None or (_double(reserve) and reserve.size(0) == d), "wrong reserve axes")
    require(
        type(max_bytes) is int and max_bytes >= 8 * (24 * k * d + 22 * k * k),
        "subspace budget exceeded",
    )
    dtype = storage if storage is not None else incoming.dtype
    require(
        dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16),
        "invalid output storage",
    )
    a = _basis(earlier, tolerance)
    b = _basis(incoming, tolerance)
    k0, k1 = a.size(1), b.size(1)
    require(k0 + k1 <= d, "not enough hidden dimensions to separate both spans")
    # Use the thin SVD even when one side has unmatched dimensions.
    u, s, v = torch.linalg.svd(a.T @ b, full_matrices=False)
    left = a @ u
    right = b @ v.T
    cross = right - left * s
    sine = cross.norm(dim=0)
    old_angle = torch.atan2(sine, s)
    target = old_angle.clamp_min(minimum)
    shared = sine <= max(1.0e-10, tolerance)
    missing = int(shared.sum())
    separate = cross / sine.clamp_min(1.0e-18)
    if missing:
        require(
            reserve is not None and reserve.size(1) >= missing,
            "provide independent reserve axes for the shared subspace",
        )
        # Use the span of A and principal directions outside A, including
        # any unpaired B directions. Avoid every occupied coordinate.
        joint = _basis(torch.cat([a, b], 1), max(1.0e-11, tolerance) * 0.5)
        if joint.size(1) != k0 + k1 - missing:
            # The measured singular spectrum straddled the chosen cutoff.
            joint = torch.linalg.svd(torch.cat([a, b], 1), full_matrices=False).U[
                :, : k0 + k1 - missing
            ]
        trial = reserve[:, :missing].T.double()
        separate[:, shared] = _fresh(trial, joint.T, tolerance).T
    after = left * torch.cos(target) + separate * torch.sin(target)
    moved = b + (after - right) @ v
    # Undo tiny drift in the proposed frame without inventing new axes.
    clean = steer.frame(moved.T)
    proposal, meta = steer.redirect(
        incoming.double(), b.T, clean, relative=max(distortion, tolerance)
    )
    w = proposal.to(dtype)
    require(finite(w), "nonfinite stored basis")
    w64 = w.double()
    old = incoming.double()
    require(
        bool(((old.norm(dim=0) == 0.0) == (w64.norm(dim=0) == 0.0)).all()),
        "a channel changed connectivity",
    )
    eq = (w64.T @ w64 - old.T @ old).norm() / (old.T @ old).norm()
    require(math.isfinite(float(eq)) and eq <= distortion, "excessive Gram distortion")
    # The target is the original effective rank. Small rounding components
    # outside the leading subspace remain explicit residuals on readout.
    l, t, _ = torch.linalg.svd(w64, full_matrices=False)
    require(t[k1 - 1] > t[0] * tolerance, "storage collapsed the incoming subspace")
    final = l[:, :k1].contiguous()
    tail = (w64 - final @ (final.T @ w64)).norm() / w64.norm()
    require(float(tail) <= distortion, "excessive off-frame rounding")
    newer = torch.linalg.svdvals(a.T @ final)
    top = min(float(newer[0]), 1.0)
    require(top <= math.cos(minimum) + slack, "separation lost in storage")
    inverse, gain = _inverse(a, final, max(1.0e-12, tolerance))
    report = dict(
        earlier_rank=k0,
        incoming_rank=k1,
        reserve_used=missing,
        before=float(old_angle.min()),
        after=math.acos(top),
        target=minimum,
        cross_before=float(s[0]),
        cross_after=top,
        storage=str(dtype),
        distortion=float(eq),
        rounding=float(tail),
        noise_gain=gain,
        moved=int((old_angle < minimum).sum()),
        travel=float((w64 - old).norm() / old.norm()),
        before_angles=old_angle.tolist(),
        after_angles=torch.acos(newer.clamp(0.0, 1.0)).tolist(),
    )
    return Split(w.contiguous(), a, final, inverse, report)
