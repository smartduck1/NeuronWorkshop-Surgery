"""Independent incoming paths in an activation metric, with optional pins for nearby decisions."""

import math
import torch
from .anchor import _states
from .graft import _require
from .systems import inverse_metric


@torch.no_grad()
def disjoint_directions(queries, protected, *, pins=None, ridge=0.1, tolerance=0.002):
    """Return D with queries @ D close to identity and pins @ D close to zero.
    Each column makes a unit change at one query. Solve in the unrounded activation basis.
    """
    _require(
        isinstance(queries, torch.Tensor) and queries.ndim == 2 and queries.shape[1] > 0,
        "expected matrix",
    )
    d = queries.shape[1]
    q = _states(queries, d)
    x = _states(protected, d)
    keys = q if pins is None else torch.cat((q, _states(pins, d)))
    _require(
        len(keys) <= d
        and q.device == x.device
        and math.isfinite(ridge)
        and ridge > 0
        and 0 < tolerance < 0.1,
        "invalid constraint count, device or precision",
    )
    reg = float(x.square().mean().clamp_min(1.0e-10)) * ridge * len(x)
    basis = inverse_metric(x, keys.T.contiguous(), reg, scaled=True)
    # Small coupled system. Recheck in the precision used for the edit.
    reduced = keys.double() @ basis.double()
    rhs = torch.eye(len(keys), len(q), device=x.device, dtype=torch.float64)
    weights, info = torch.linalg.solve_ex(reduced, rhs)
    _require(int(info) == 0, "conflicting protected directions")
    bank = (basis.double() @ weights).float()
    residual = (keys @ bank - rhs.float()).abs().max()
    _require(
        torch.isfinite(bank).all() and float(residual) <= tolerance,
        "precision loss or incompatible constraints",
    )
    return bank, dict(
        targets=len(q),
        pins=len(keys) - len(q),
        protected=len(x),
        max_error=float(residual),
        rms=(x @ bank).square().mean(0).sqrt().tolist(),
        norm=bank.norm(dim=0).tolist(),
    )


def margins(logits, expected):
    """Signed target logit minus its strongest alternative. A tie is not a robust pass."""
    _require(
        isinstance(logits, torch.Tensor)
        and logits.ndim == 2
        and len(logits) > 0
        and logits.size(1) > 1
        and logits.is_floating_point()
        and torch.isfinite(logits).all(),
        "bad logits",
    )
    y = torch.as_tensor(expected, device=logits.device)
    _require(
        y.ndim == 1
        and len(y) == len(logits)
        and y.dtype in (torch.int32, torch.int64)
        and y.min() >= 0
        and y.max() < logits.size(1),
        "bad labels",
    )
    b = logits.float()
    best = b.topk(2, dim=1)
    target = b.gather(1, y.long()[:, None]).flatten()
    other = torch.where(best.indices[:, 0] == y, best.values[:, 1], best.values[:, 0])
    return target - other


def certify(runs, *, minimum=0.2):
    """Combine independent {case: signed margin} evaluations. Missing cases fail closed."""
    _require(
        bool(runs) and math.isfinite(minimum) and minimum > 0,
        "need a positive threshold and runs",
    )
    batches = list(runs)
    first = runs[batches[0]]
    _require(
        bool(first) and all(set(s) == set(first) for s in runs.values()),
        "unmatched cases",
    )
    rows = {}
    for k in first:
        vals = {name: float(runs[name][k]) for name in batches}
        _require(all(math.isfinite(x) for x in vals.values()), "nonfinite score")
        low = min(vals.values())
        rows[k] = dict(
            worst=low,
            best=max(vals.values()),
            weakest=min(vals, key=vals.get),
            passed=low >= minimum,
        )
    return dict(cases=rows, minimum=minimum, passed=all(r["passed"] for r in rows.values()))
