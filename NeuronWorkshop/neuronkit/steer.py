"""Redirect an existing signal through a frozen network while protecting its geometry."""

from __future__ import annotations
import math
import torch
from .graft import _require
from .systems import finite


def _matrix(x):
    _require(
        isinstance(x, torch.Tensor)
        and x.is_floating_point()
        and x.ndim == 2
        and min(x.shape) > 0
        and x.size(0) <= x.size(1)
        and finite(x),
        "expected a finite short, wide row frame",
    )


def _check_axes(x):
    _matrix(x)
    z = x.double()
    _require(
        (z @ z.T - torch.eye(len(z), dtype=z.dtype, device=z.device)).abs().max() <= 1e-5,
        "axes must be orthonormal rows",
    )
    return z


def _away(x, avoid):
    return x if avoid is None else x - (x @ avoid.T) @ avoid


@torch.no_grad()
def frame(x, *, avoid=None):
    """Closest row isometry in the remaining subspace via a thin polar factor.

    Unlike QR, a small update preserves axis signs without manual flips.
    A collapsed or numerically rank-deficient frame is never filled at random.
    """
    _matrix(x)
    z = x.double()
    if avoid is not None:
        p = _check_axes(avoid)
        _require(
            p.device == z.device and p.size(1) == z.size(1) and len(p) + len(z) <= z.size(1),
            "incompatible protected subspace",
        )
        # Protect against small nonorthogonality after float32 storage.
        z = z - torch.linalg.solve(p @ p.T, p @ z.T).T @ p
    vals, vectors = torch.linalg.eigh(z @ z.T)
    _require(
        finite(vals)
        and vals[0] > max(float(vals[-1]), float(x.double().square().mean(1).max())) * 1e-12,
        "signal path would collapse",
    )
    q = ((vectors * vals.rsqrt()) @ vectors.T) @ z
    q = q.to(dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    _check_axes(q)
    if avoid is not None:
        _require((q.double() @ p.T).abs().max() < 1e-5, "projection leakage")
    return q


@torch.no_grad()
def advance(axes, gradient, *, step, avoid=None):
    """Take an ascent step in the tangent plane. step bounds Frobenius travel.

    Pass the negative loss gradient for minimization. Returned distances refer
    to the frame, not the size of the final model edit. Full replay is required.
    """
    q = _check_axes(axes)
    _require(
        gradient.shape == q.shape
        and gradient.device == q.device
        and gradient.is_floating_point()
        and finite(gradient)
        and math.isfinite(step)
        and 0 < step <= 1,
        "invalid gradient or travel bound",
    )
    p = None
    if avoid is not None:
        p = _check_axes(avoid)
        _require(
            q.device == p.device and q.size(1) == p.size(1) and (q @ p.T).abs().max() < 1e-5,
            "initial frame overlaps protected rows",
        )
    g = _away(gradient.double(), p)
    prod = g @ q.T
    direction = g - ((prod + prod.T) * 0.5) @ q
    strength = float(direction.norm())
    base = float(gradient.double().norm())
    _require(math.isfinite(base) and math.isfinite(strength), "unstable direction")
    frozen = strength <= max(1e-300, base * 1e-6)
    result = q if frozen else frame(q + direction * (step / strength), avoid=p)
    result = result.to(dtype=torch.float64 if axes.dtype == torch.float64 else torch.float32)
    delta = result.double() - q
    return result, dict(
        stationary=frozen,
        gradient=base,
        usable=strength,
        movement=float(delta.norm()),
        predicted=float((delta * gradient.double()).sum()),
    )


@torch.no_grad()
def redirect(outgoing, before, after, *, relative=1e-4):
    """Map the old outgoing columns into new axes, preserving their Gram matrix.

    outgoing is a Linear weight with shape [features, channels]. Fails closed
    if columns also carry material signal outside the old frame. The returned
    tensor has the original storage type, with post-rounding error reported.
    """
    a, b = _check_axes(before), _check_axes(after)
    _require(
        a.shape == b.shape
        and a.device == b.device
        and isinstance(outgoing, torch.Tensor)
        and outgoing.ndim == 2
        and outgoing.size(0) == a.size(1)
        and outgoing.size(1) > 0
        and outgoing.device == a.device
        and outgoing.is_floating_point()
        and finite(outgoing)
        and math.isfinite(relative)
        and 0 < relative < 1,
        "incompatible redirection",
    )
    w = outgoing.double()
    vec = a @ w
    scale = w.norm(dim=0)
    _require((scale > 0).any() and finite(scale), "direction has no signal")
    leak = float(((w - a.T @ vec).norm(dim=0) / scale.clamp_min(1e-300)).max())
    _require(leak <= relative, "weight has unmodelled signal outside requested axes")
    result = (b.T @ vec).to(outgoing.dtype)
    _require(finite(result), "weight overflow")
    # Small memory footprint for the common case of many outgoing columns.
    # A relative perturbation e in the factors bounds Gram error by 2e+e^2
    # in units of the product of the two corresponding column norms, plus
    # input and output frame orthogonality errors.
    delta = result.double() - b.T @ vec
    rounding = float((delta.norm(dim=0) / scale.clamp_min(1e-300)).max())
    _require(math.isfinite(rounding) and rounding <= relative, "redirection precision limit")
    return result, dict(
        leakage=leak, rounding=rounding, movement=float((result.double() - w).norm() / w.norm())
    )
