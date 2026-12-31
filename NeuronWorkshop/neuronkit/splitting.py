"""Alternating direction solver for coupled weight bounds.

Use when an ordinary active first-order search stalls on near-parallel
observations. The split uses an observation-space Cholesky factor. No
feature-by-output Jacobian is materialized. The stored proposal is
independently projected on all observations before it is returned.
"""

from __future__ import annotations
import math
import torch
from .coupled import Coupled, Proposal
from .systems import finite
from .graft import _require


def _block(gram, x, z, lower, upper, inv_rho, relaxation, iterations, threshold):
    # Let x denote the inverse of I + Gram / inv_rho. In the split
    # constraint v = design @ step the feature step is design.T @ z.
    # Represent the sample image as v - u - inv_rho * z, avoiding a
    # second dense product per iteration. Restart with the last step.
    v = (gram @ z).clamp(lower, upper)
    u = -z * inv_rho
    for j in range(1, iterations + 1):
        a = x @ (v - u)
        prediction = v + (1.0 - relaxation) * u - relaxation * a
        r = prediction.clamp(lower, upper)
        dual = prediction - r
        if j % 32 == 0:
            residual = torch.maximum((r - v).abs(), (dual - u).abs()).amax()
            if float(residual) <= threshold:
                break
        u, v = dual, r
    return a / inv_rho, j


@torch.no_grad()
def split_fit(
    system,
    weight,
    lower,
    upper,
    *,
    inv_rho=0.01,
    relaxation=1.6,
    correction=0.0,
    passes=16,
    max_active=512,
    add_rows=96,
    iterations=512,
    clearance=0.0,
    tolerance=0.0,
    radius=None,
    threshold=1.0e-11,
):
    """Minimize Euclidean displacement subject to the same Coupled constraints.

    inv_rho is the reciprocal ADMM penalty, not an allowance on errors.
    correction (0..1) feeds observed storage roundoff back into subsequent
    active solves. The optional movement cap is checked at acceptance.
    Failed attempts never return weights. An unresolved attempt does not
    prove infeasibility or the absence of alternate routes.
    """
    _require(
        isinstance(system, Coupled)
        and all(type(k) is int and k > 0 for k in (passes, max_active, add_rows, iterations))
        and all(
            type(k) in (float, int) and math.isfinite(k) and k >= 0
            for k in (inv_rho, relaxation, correction, clearance, tolerance, threshold)
            + (() if radius is None else (radius,))
        )
        and inv_rho > 0
        and 0 < relaxation < 2
        and correction <= 1,
        "invalid split settings",
    )
    s = system
    s._check(weight)
    _require(s._capacity(1) <= s.limit, "insufficient solve budget")
    requested = min(s.size, max_active)
    capacity, high = 1, requested
    while high > capacity:
        mid = (high + capacity + 1) // 2
        if s._capacity(mid) <= s.limit:
            capacity = mid
        else:
            high = mid - 1
    max_active = capacity
    base = weight.detach().clone()
    prev = s.project(base)
    lo, hi = s._bounds(prev, lower, upper)
    origin = base.double()
    start = prev.flatten()
    old = start
    used = torch.zeros(s.size, dtype=torch.bool, device=s.device)
    selected = torch.empty(0, device=s.device, dtype=torch.long)
    z = start.new_zeros(0)
    trial = base
    it = 0
    trace = []

    def finish(status, matrix=None):
        return Proposal(
            base,
            matrix,
            dict(
                status=status,
                trace=trace,
                active=selected.tolist(),
                observations=s.size,
                channels=base.size(0),
                features=base.size(1),
                explicit_design_elements=s.size * base.numel(),
                gram_elements=len(selected) ** 2,
                solver="split",
                inv_rho=inv_rho,
                relaxation=relaxation,
                correction=correction,
                max_active=max_active,
                requested=requested,
                max_bytes=s.limit,
                tolerance=tolerance,
                clearance=clearance,
                threshold=threshold,
            ),
        )

    for outer in range(passes + 1):
        err = torch.maximum(lo - old, old - hi).clamp_min(0.0)
        bad = err > tolerance
        distance = float((trial.double() - origin).norm())
        _require(finite(err) and math.isfinite(distance), "movement or residual overflow")
        trace.append(
            dict(
                active=len(selected),
                misses=int(bad.sum()),
                max_violation=float(err.max()),
                movement=distance,
                steps=it,
            )
        )
        if not bad.any() and (radius is None or distance <= radius):
            return finish("accepted", trial.clone())
        if outer == passes:
            break
        count = min(add_rows, max_active - len(selected), int((bad & ~used).sum()))
        if not count and len(selected) == capacity < requested and bool((bad & ~used).any()):
            return finish("budget")
        if count:
            _require(s._capacity(len(selected) + count) <= s.limit, "active split exceeds budget")
            rows = err.masked_fill(used, -1.0).topk(count).indices
            selected = torch.cat([selected, rows])
            used[rows] = True
            x, q = s._gather(selected)
            norm = x.norm(dim=1) * q.norm(dim=1)
            if (norm == 0).any():
                return finish("zero_response")
            _require(finite(norm), "unstable scaling")
            # Normalize the two feature factors separately to prevent
            # overflow in the unscaled Gram product.
            a = x / x.norm(dim=1, keepdim=True)
            b = q / q.norm(dim=1, keepdim=True)
            gram = (a @ a.T) * (b @ b.T)
            lam = gram.clone()
            lam.diagonal().add_(inv_rho)
            L, info = torch.linalg.cholesky_ex(lam)
            if int(info):
                return finish("unstable_factor")
            shrink = torch.cholesky_inverse(L) * inv_rho
            del a, b, L, lam
            _require(finite(shrink), "inverse overflow")
            bottom = (lo[selected] - start[selected]) / norm
            top = (hi[selected] - start[selected]) / norm
            inset = torch.minimum((top - bottom) * 0.5, clearance / norm)
            low = bottom + inset
            high = top - inset
            _require(
                ((bottom < torch.inf) & (top > -torch.inf) & (low <= high + 1.0e-13)).all(),
                "invalid scaled interval",
            )
            high = torch.maximum(low, high)
            z = torch.cat([z, z.new_zeros(count)])
        if not len(selected):
            return finish("no_active")
        bias = 0.0
        if correction and outer:
            current = (old[selected] - start[selected]) / norm
            bias = correction * (current - gram @ z)
        z, it = _block(
            gram, shrink, z, low - bias, high - bias, inv_rho, relaxation, iterations, threshold
        )
        _require(finite(z), "split overflow")
        candidate = (origin + (q.T * (z / norm)) @ x).to(weight)
        if not finite(candidate):
            return finish("storage_overflow")
        if not count and torch.equal(candidate, trial):
            return finish("active_limit" if len(selected) >= max_active else "stalled")
        trial = candidate
        old = s.project(trial).flatten()
    return finish("unresolved")
