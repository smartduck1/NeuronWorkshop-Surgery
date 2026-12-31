"""Discover and add missing directions using the worst current violations.

The minimum movement in the metric M = X.T X + ridge I has a dual in
observation space. A constraint contributes a direction M^-1 x only if it
is active. Add violated constraints in small groups, reuse their cross
products, and recheck all rows (including controls) after each expansion.
Usable independently or after a proposed edit fails to fit in its span.
"""

from __future__ import annotations
import math
import torch
from .bands import Bands, Solution, _box, _err, _ok
from .graft import _require
from .systems import finite


@torch.no_grad()
def expand(
    model,
    weight,
    lower,
    upper,
    *,
    block=32,
    budget=256,
    steps=96,
    clearance=0.0,
    tolerance=0.0,
    max_bytes=256 * 1024**2,
):
    """Solve in the span of a bounded number of measured hidden states.

    model is a shared Bands design. Compare to model.solve for many active
    constraints. Weight is [outputs, features]. budget caps the number of
    selected states. max_bytes excludes the existing design, solver and
    library workspace. Bounds are inclusive and [cases, outputs] or scalar.
    No weight is returned on a failed search. In particular, failure to
    converge is not evidence that the requested edit is impossible.
    """
    _require(isinstance(model, Bands), "expected a prepared Bands design")
    m = model._map
    m.verify()
    x = m.x
    _require(
        _ok(weight)
        and weight.device == x.device
        and weight.size(1) == x.size(1)
        and all(type(q) is int and q > 0 for q in (block, budget, steps, max_bytes))
        and all(
            type(q) in (int, float) and math.isfinite(q) and q >= 0 for q in (clearance, tolerance)
        ),
        "bad search configuration",
    )
    n, d = x.shape
    p = len(weight)
    limit = min(budget, n)
    estimate = 8 * (
        4 * limit * d + 4 * limit * limit + 16 * limit * p + 4 * d * p + 12 * n * p + 6 * n
    )
    _require(estimate <= max_bytes, "active repair exceeds budget")
    start = weight.double()
    initial = x @ start.T
    _require(finite(initial), "nonfinite initial response")
    lo, hi = _box(lower, initial), _box(upper, initial)
    _require(((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "bad bounds")
    inset = torch.minimum((hi - lo) * 0.5, lo.new_tensor(float(clearance)))
    a, b = lo - initial + inset, hi - initial - inset
    _require(((a <= b + 1e-12) & (a < torch.inf) & (b > -torch.inf)).all(), "unusable bounds")
    visited = torch.zeros(n, dtype=torch.bool, device=x.device)
    at = torch.empty(0, dtype=torch.long, device=x.device)
    directions = x.new_empty(d, limit)
    gram = x.new_empty(limit, limit)
    dual = x.new_zeros(limit, p)
    trace = []
    stored = weight.detach().clone()

    def done(status):
        m.verify()
        return Solution(
            stored if status == "accepted" else None,
            miss.nonzero(),
            dict(
                status=status,
                selected=at.cpu().tolist(),
                trace=trace,
                steps=steps,
                ridge=m.ridge,
                estimated_bytes=estimate,
                rows=n,
                outputs=p,
                clearance=clearance,
                tolerance=tolerance,
            ),
        )

    while True:
        prediction = initial if not len(at) else x @ stored.double().T
        err = _err(prediction, lo, hi)
        _require(finite(prediction) and finite(err), "numerical overflow")
        miss = err > tolerance
        trace.append(
            dict(
                basis=len(at),
                violations=int(miss.sum()),
                peak=float(err.max()),
                movement=float((stored.double() - start).norm()),
            )
        )
        if not miss.any():
            return done("accepted")
        r = len(at)
        if r == n:
            return done("unresolved")
        if r >= limit:
            return done("budget")
        severity = err.amax(1).masked_fill(visited, -1.0)
        count = min(block, limit - r, int((severity > tolerance).sum()))
        if count == 0:
            return done("unresolved")
        # Stable tie breaking. Do not select already opened constraints.
        take = severity.argsort(descending=True, stable=True)[:count]
        visited[take] = True
        at = torch.cat([at, take])
        k = len(at)
        v = m.inverse(x[take].T)
        directions[:, r:k] = v
        gram[:k, r:k] = x[at] @ v
        if r:
            gram[r:k, :r] = gram[:r, r:k].T
        H = gram[:k, :k]
        _require(finite(H), "response metric overflow")
        # A principal submatrix of X M^-1 X.T has spectral norm <= 1.
        # A tighter certified upper bound helps with weak directions.
        scale = min(float(H.abs().sum(1).max()), 1.0)
        if scale <= 0:
            return done("zero_response")
        left = a[at] / scale
        right = b[at] / scale
        G = H / scale
        current = dual[:k]
        extrap = current
        t = 1.0
        for i in range(steps):
            z = extrap - G @ extrap
            nxt = (z + left).clamp_min_(0.0) + (z + right).clamp_max_(0.0)
            t2 = (1 + math.sqrt(1 + 4 * t * t)) * 0.5
            extrap = torch.lerp(nxt, current, (1 - t) / t2)
            t = t2
            current = nxt
        if not finite(current):
            return done("dual_overflow")
        dual[:k] = current
        candidate = (start + (directions[:, :k] @ current).T).to(weight)
        if not finite(candidate):
            return done("storage_overflow")
        stored = candidate
