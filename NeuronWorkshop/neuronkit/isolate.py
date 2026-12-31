"""Fit one native row matrix to selected signals, unchanged drives, and a separate quiet region."""

import math
import torch
from .graft import _require
from .envelope import _matrix


@torch.no_grad()
def isolate(
    rows,
    states,
    expected,
    quiet,
    *,
    cut=-16.0,
    clearance=140.0,
    tolerance=0.25,
    keep=6.0,
    ridge=0.01,
    steps=170,
):
    """Constrain positive and partly open drives. Do not fit exact values far below cutoff."""
    _require(
        _matrix(rows) and _matrix(states) and _matrix(expected) and _matrix(quiet),
        "finite floating point matrices required",
    )
    _require(
        rows.size(1) == states.size(1) == quiet.size(1)
        and expected.shape == (len(states), len(rows))
        and all(v.device == rows.device for v in [states, quiet, expected]),
        "activation shapes do not agree",
    )
    _require(
        all(math.isfinite(a) for a in (cut, clearance, tolerance, keep, ridge))
        and cut < 0
        and clearance >= -cut
        and min(keep, ridge) > 0
        and tolerance >= 0
        and type(steps) is int
        and steps > 0,
        "invalid isolation settings",
    )
    x = states.float()
    c = quiet.float()
    y = expected.float()
    w = rows.float().T.contiguous().clone()
    # Closed responses have no lower bound. Quiet traces are not needed during deployment.
    low = torch.where(y < cut, -torch.inf, y - tolerance)
    high = torch.where(y < cut, cut, y + tolerance)
    system = keep * (x.T @ x) + c.T @ c
    system.diagonal().add_(ridge)
    l, info = torch.linalg.cholesky_ex(system)
    _require(int(info) == 0, "singular system")

    def signal(a):
        return torch.maximum(torch.minimum(a, high), low) - a

    for i in range(steps):
        d = keep * (x.T @ signal(x @ w)) - c.T @ (c @ w + clearance).relu()
        w += torch.cholesky_solve(d, l)
    result = w.T.to(rows.dtype).contiguous()
    _require(torch.isfinite(result).all(), "edit overflow")
    actual = result.T.float()
    residual = signal(x @ actual).abs()
    _require(
        torch.isfinite(residual).all() and torch.isfinite(c @ actual).all(),
        "nonfinite drive",
    )
    return result, dict(
        max_error=float(residual.max()),
        quiet_peak=float((c @ actual).max()),
        quiet_active=int(((c @ actual).amax(1) > 0).sum()),
        change=float((actual - rows.float().T).norm()),
    )
