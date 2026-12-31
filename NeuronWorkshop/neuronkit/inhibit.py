"""Silence accidental firing without discarding useful neurons.

Find a single input direction added to an existing group of gate rows.
The installed parameter is just a weight matrix. No input flags, branches,
test labels, masks, string operations or new forward operations are needed.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .graft import _require
from .bands import _ok
from .bounds import repair
from .systems import finite


@dataclass(frozen=True)
class Correction:
    weight: torch.Tensor | None
    offset: torch.Tensor | None
    report: dict


def _scores(x, w, chunk):
    t = w.double().T
    z = torch.cat([u.double() @ t for u in x.split(chunk)])
    _require(finite(z), "gate score overflow")
    return z


def _chol(x, mask, ridge, chunk):
    d = x.shape[1]
    g = torch.eye(d, dtype=torch.float64, device=x.device)
    g *= ridge
    for v, b in zip(x.split(chunk), mask.split(chunk), strict=True):
        z = v[b].double()
        if z.numel():
            g.addmm_(z.T, z)
    _require(finite(g), "nonfinite protective metric")
    L, c = torch.linalg.cholesky_ex(g)
    _require(not int(c) and finite(L), "unstable protection metric")
    return L


@torch.no_grad()
def suppress(
    weight,
    active,
    quiet,
    *,
    margin=0.1,
    movement=0.01,
    ridge=0.01,
    clearance=0.002,
    chunk=4096,
    add=96,
    limit=960,
    passes=16,
    iterations=260,
    max_bytes=1024**3,
):
    """Protect signed firing on active. Require every quiet drive <= -margin.

    Inputs X are [cases, features], W is [neurons, features]. Activation
    here means max(0, X W^T) before any further nonlinearity. Keep all
    positive drives positive within movement (absolute). Keep all other
    active-set drives nonpositive. One common offset constrains the edit
    to rank one BEFORE storage rounding. Verify the rounded matrix in
    double precision over all supplied cases. Also replay real kernels.
    A rejected result never returns proposed weights.

    Minimize offset size in the regularized metric of positive rows.
    Work only on the worst violated constraints in each iteration. Budget
    excludes input tensors, library workspace and device allocator caches.
    """
    _require(
        all(_ok(t) for t in (weight, active, quiet))
        and weight.device == active.device == quiet.device
        and active.dtype == quiet.dtype
        and weight.size(1) == active.size(1) == quiet.size(1),
        "invalid gate data",
    )
    _require(
        all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in (margin, movement, ridge, clearance)
        )
        and ridge > 0
        and movement > 0
        and all(
            type(v) is int and v > 0 for v in (chunk, add, limit, passes, iterations, max_bytes)
        ),
        "bad suppression settings",
    )
    n, d, c = len(active) + len(quiet), weight.size(1), len(weight)
    limit = min(n, limit)
    budget = 8 * (
        5 * d * d
        + 14 * limit * d
        + 10 * limit * limit
        + n * (18 + 15 * c)
        + 4 * min(n, chunk) * d
        + 6 * d * c
    )
    _require(budget <= max_bytes, "suppression workspace exceeds budget")
    a, b = _scores(active, weight, chunk), _scores(quiet, weight, chunk)
    fired = a > 0
    # Positive drives retain at least half their value even if very small.
    # Negative drives get only an upper bound. This freedom matters when
    # one member of a group almost fires on a different member's input.
    low = torch.where(fired, torch.maximum(a - movement, 0.5 * a), -torch.inf) - a
    high = torch.where(fired, a + movement, 0.0) - a
    lo = torch.cat((low.amax(1), b.new_full((len(b),), -math.inf)))
    hi = torch.cat((high.amin(1), -margin - b.amax(1)))
    rows = torch.empty(0, dtype=torch.long, device=weight.device)
    seen = torch.zeros(n, dtype=torch.bool, device=weight.device)
    trace = []
    zero = lo.new_zeros(d)
    offset = zero
    candidate = weight.clone()
    base = weight.double()
    L = None
    inner = None

    def result(reason):
        info = dict(
            status=reason,
            limit=limit,
            estimated_bytes=budget,
            started=int((b > 0).any(1).sum()),
            protected=int(fired.any(1).sum()),
            trace=trace,
            selected=rows.tolist(),
            quiet=len(b),
            active=len(a),
            margin=margin,
            movement=movement,
            inner=inner.report["status"] if inner else None,
        )
        return Correction(
            candidate if reason == "accepted" else None,
            offset if reason == "accepted" else None,
            info,
        )

    for step in range(passes + 1):
        if step:
            v, u = _scores(active, candidate, chunk), _scores(quiet, candidate, chunk)
        else:
            v, u = a, b
        shift = v - a
        err = torch.cat((torch.maximum(low - shift, shift - high).amax(1), u.amax(1) + margin))
        _require(finite(err), "nonfinite margin")
        misses = err > 0
        drift = float(torch.where(fired, shift.abs(), 0.0).max())
        # Native inequalities after storage conversion, independently checked.
        good = torch.equal(v > 0, fired) and drift <= movement and float(u.max()) <= -margin
        trace.append(
            dict(
                step=step,
                selected=len(rows),
                violations=int(misses.sum()),
                highest=float(u.max()),
                live_change=drift,
                worst=float(err.clamp_min(0.0).max()),
                norm=float(offset.norm()),
                signs=int(((v > 0) != fired).sum()),
            )
        )
        if good:
            return result("accepted")
        if step == passes:
            break
        count = min(add, limit - len(rows), int((misses & ~seen).sum()))
        if count < 1:
            return result("capacity" if len(rows) >= limit else "numerical_or_infeasible")
        more = err.masked_fill(seen, -math.inf).topk(count).indices
        seen[more] = True
        rows = torch.cat((rows, more))
        if L is None:
            L = _chol(active, fired.any(1), ridge, chunk)
        hot = rows < len(a)
        x = base.new_empty(len(rows), d)
        x[hot] = active[rows[hot]].double()
        x[~hot] = quiet[rows[~hot] - len(a)].double()
        whitened = torch.linalg.solve_triangular(L, x.T, upper=False).T.contiguous()
        inner = repair(
            zero,
            whitened,
            lo[rows],
            hi[rows],
            clearance=clearance,
            max_active=len(x),
            add_rows=min(len(x), max(count, 256)),
            passes=10 + len(x) // 256,
            iterations=iterations,
            chunk=chunk,
        )
        if inner.weight is None:
            return result("inner_rejected")
        offset = torch.linalg.solve_triangular(L.T, inner.weight[:, None], upper=True)[:, 0]
        candidate = (base + offset).to(weight)
        if not finite(candidate):
            return result("storage_overflow")
    return result("unresolved")
