"""Small signed dual for linear response intervals.

The unknown z is nonnegative at the lower faces, nonpositive at the upper
faces, and zero on inactive rows. Batch-pivoting a plausible set of faces
can avoid hundreds of iterations. Cycle, singularity or budget exhaustion
returns to an accelerated proximal step. Validate the final stored weights
on *all* observations even after a successful active-face solve.
"""

from __future__ import annotations
import math
import torch
from .graft import _require
from .systems import finite


def _clip(z, low, high):
    return (z + low).clamp_min_(0.0) + (z + high).clamp_max_(0.0)


def _pivot(gram, lo, hi, warm, attempts, tol):
    if not attempts:
        return None, 0
    pos = (warm > 0) | (lo > 0)
    neg = ((warm < 0) | (hi < 0)) & ~pos
    pos = pos & (lo > -torch.inf)
    neg = neg & (hi < torch.inf)
    flat = lo == hi
    for step in range(1, attempts + 1):
        use = pos | neg | flat
        y = torch.zeros_like(warm)
        loc = use.nonzero().flatten()
        if len(loc):
            M = gram if len(loc) == len(lo) else gram[loc[:, None], loc]
            H, code = torch.linalg.cholesky_ex(M)
            if int(code) or not finite(H):
                return None, step
            b = torch.where(pos, lo, hi)[loc]
            y[loc] = torch.cholesky_solve(b[:, None], H)[:, 0]
            if not finite(y):
                return None, step
        q = gram @ y
        if not finite(q):
            return None, step
        # At the fixed point a positive multiplier lies exactly on a lower
        # face, a negative one on an upper face, all others inside.
        z = _clip(y - q, lo, hi)
        if float((z - y).abs().max()) <= tol and float(torch.maximum(lo - q, q - hi).max()) <= tol:
            return y, step
        new_pos, new_neg = z > 0, z < 0
        if torch.equal(new_pos, pos) and torch.equal(new_neg, neg):
            break
        pos, neg = new_pos, new_neg
    return None, step


@torch.no_grad()
def solve(
    gram,
    lower,
    upper,
    *,
    warm=None,
    iterations=256,
    pivots=6,
    tolerance=1.0e-11,
    max_bytes=256 * 1024**2,
):
    """Return (dual, diagnostics) for a small double-precision PSD Gram.

    Use gram = A @ A.T with bounds on A @ delta, not absolute outputs.
    The primal update is delta = A.T @ dual. Infinite outer bounds are
    allowed. Input data and library scratch are outside the byte budget.
    Failure to reach stationarity does not prove infeasibility. For an
    infeasibility or budget witness see bounds.check_witness.
    """
    g, lo, hi = gram, lower, upper
    _require(
        isinstance(g, torch.Tensor)
        and g.dtype == torch.float64
        and g.ndim == 2
        and g.size(0) == g.size(1) > 0
        and finite(g)
        and isinstance(lo, torch.Tensor)
        and isinstance(hi, torch.Tensor)
        and all(
            z.shape == (len(g),) and z.device == g.device and z.dtype == g.dtype for z in (lo, hi)
        )
        and (lo < torch.inf).all()
        and (hi > -torch.inf).all()
        and (lo <= hi).all(),
        "supply a finite Gram and nonempty intervals",
    )
    _require(
        type(iterations) is int
        and iterations > 0
        and type(pivots) is int
        and pivots >= 0
        and type(tolerance) in (int, float)
        and math.isfinite(tolerance)
        and tolerance >= 0
        and type(max_bytes) is int
        and 8 * (5 * g.numel() + 48 * len(g)) <= max_bytes,
        "bad settings or excessive workspace",
    )
    _require(
        (g.diagonal() >= 0).all() and torch.allclose(g, g.T, rtol=1.0e-11, atol=1.0e-13),
        "not a symmetric Gram",
    )
    z = torch.zeros_like(lo) if warm is None else warm
    _require(
        isinstance(z, torch.Tensor)
        and z.shape == lo.shape
        and z.device == g.device
        and z.dtype == g.dtype
        and finite(z),
        "bad warm start",
    )
    z = _clip(
        z,
        torch.zeros_like(lo).masked_fill(lo == -torch.inf, -torch.inf),
        torch.zeros_like(hi).masked_fill(hi == torch.inf, torch.inf),
    )
    trial, count = _pivot(g, lo, hi, z, min(pivots, iterations), tolerance)
    used = 0
    if trial is not None:
        z = trial
    else:
        try:
            L = (
                float(torch.linalg.eigvalsh(g)[-1])
                if len(g) <= 512
                else float(g.abs().sum(1).max())
            )
        except RuntimeError:
            L = float(g.abs().sum(1).max())
        _require(math.isfinite(L) and L > 0, "no usable update")
        step = 0.999 / L
        v = z
        a, b = step * lo, step * hi
        t = 1.0
        for i in range(iterations):
            q = torch.addmv(v, g, v, alpha=-step)
            y = _clip(q, a, b)
            u = (1 + math.sqrt(1 + 4 * t * t)) * 0.5
            v = torch.lerp(y, z, (1 - t) / u)
            t, z = u, y
            used += 1
            if pivots and used in (16, 64, 192) and used < iterations:
                trial, extra = _pivot(g, lo, hi, z, 1, tolerance)
                count += extra
                if trial is not None:
                    z = trial
                    break
    response = g @ z
    residual = (_clip(z - response, lo, hi) - z).abs()
    violation = torch.maximum(lo - response, response - hi).clamp_min_(0.0)
    _require(
        finite(z) and finite(response) and finite(residual) and finite(violation), "dual overflow"
    )
    err = float(residual.max())
    bad = float(violation.max())
    return z, dict(
        pivots=count,
        iterations=used,
        stationary=max(err, bad) <= tolerance,
        error=err,
        violation=bad,
        support=int(z.count_nonzero()),
    )
