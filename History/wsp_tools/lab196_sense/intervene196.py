"""Minimal-change response editing with protected directions and reversible installation."""

from base196 import *
from links196 import *
from contextlib import contextmanager


def protected_edit(weight, requests, wanted, anchors, ridge=2.0, limit=0.40):
    # Use only the subspace orthogonal to already trusted responses.
    need(0 < limit <= 1 and ridge > 0, "unbounded edit")
    tensors = (weight, requests, wanted, anchors)
    need(all(z.ndim == 2 and torch.isfinite(z).all() for z in tensors), "invalid data")
    w, x, y, a = [z.double() for z in tensors]
    need(
        a.shape[1] == x.shape[1] == w.shape[1] and y.shape == (x.shape[0], w.shape[0]),
        "dimension mismatch",
    )
    if len(a):
        u, s, v = torch.linalg.svd(a, full_matrices=False)
        basis = v[s > s.max() * 1.0e-9]
        d = x - (x @ basis.T) @ basis
    else:
        d = x
    residual = y - x @ w.T
    coef = torch.linalg.solve(
        d @ d.T + ridge * torch.eye(len(d), device=d.device, dtype=d.dtype), residual
    )
    change = coef.T @ d
    change = change * min(
        1.0, limit * float(w.norm()) / max(1.0e-12, float(change.norm()))
    )
    update = change.to(weight.dtype)
    drift = float((a @ update.double().T).abs().max()) if len(a) else 0.0
    need(drift < 1.0e-4, "protected directions changed")
    return update, dict(
        relative_norm=float(change.norm() / w.norm()),
        max_anchor_drift=drift,
        fit_before=float(residual.square().mean()),
        fit_after=float((residual - x @ change.T).square().mean()),
        rank=int(torch.linalg.matrix_rank(update.float())),
    )


@contextmanager
def temporary(module, name, change):
    weight = module.get_parameter(name)
    need(
        not weight.requires_grad
        and weight.shape == change.shape
        and torch.isfinite(change).all(),
        "unsafe change",
    )
    backup = weight.detach().clone()
    try:
        with torch.no_grad():
            weight.copy_(backup + change)
            need(torch.isfinite(weight).all(), "unstable parameters")
        yield
    finally:
        with torch.no_grad():
            weight.copy_(backup)
        need(torch.equal(weight, backup), "rollback failed")
