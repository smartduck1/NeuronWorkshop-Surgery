"""Repair a stored connection against two-sided activation bounds.

Find a small movement from a reference weight by a signed dual iteration
on the rows which actually violate the bounds. Accept only after checking
the whole panel in the requested storage type. A failed search may also
return a sparse, independently checkable lower bound on the required move.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Witness:
    rows: torch.Tensor
    multipliers: torch.Tensor


@dataclass(frozen=True)
class Repair:
    weight: torch.Tensor | None
    witness: Witness | None
    report: dict


def _inputs(weight, states, lower, upper, radius, tolerance):
    _require(
        isinstance(states, torch.Tensor)
        and states.ndim == 2
        and min(states.shape) > 0
        and states.is_floating_point()
        and finite(states),
        "need finite case by feature matrix",
    )
    _require(
        isinstance(weight, torch.Tensor)
        and weight.shape == (states.size(1),)
        and weight.is_floating_point()
        and weight.device == states.device
        and finite(weight),
        "invalid reference vector",
    )
    _require(
        radius is None or (not isinstance(radius, bool) and math.isfinite(radius) and radius >= 0),
        "invalid movement budget",
    )
    _require(math.isfinite(tolerance) and tolerance >= 0, "invalid tolerance")

    def bound(v):
        z = torch.as_tensor(v, dtype=torch.float64, device=states.device)
        _require(z.shape in ((), (len(states),)), "expected scalar or one bound per case")
        return z.expand(len(states))

    lo = bound(lower)
    hi = bound(upper)
    _require(
        ((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "inverted or invalid bounds"
    )
    return lo, hi


def _witness(weight, states, lo, hi, radius, tolerance, witness):
    rows, z = witness.rows, witness.multipliers
    _require(
        rows.dtype == torch.long
        and rows.ndim == 1
        and len(rows) > 0
        and len(rows) == len(rows.unique())
        and rows.min() >= 0
        and rows.max() < len(states)
        and z.shape == rows.shape
        and z.is_floating_point()
        and finite(z)
        and (z != 0).all(),
        "invalid witness",
    )
    idx = rows.to(device=states.device)
    v = z.to(device=states.device, dtype=torch.float64)
    unit = v / v.abs().sum()
    x = states[idx].double()
    # Every positive multiplier uses a lower bound. Negative ones use upper.
    # Therefore any feasible delta obeys (unit @ x) @ delta >= demand.
    goal = torch.where(unit > 0, lo[idx] - tolerance, hi[idx] + tolerance)
    _require(finite(goal) and finite(unit) and (unit != 0).all(), "invalid unbounded constraint")
    demand = float(unit @ (goal - x @ weight.double()))
    vector = unit @ x
    norm = float(torch.linalg.vector_norm(vector))
    _require(math.isfinite(demand) and math.isfinite(norm), "nonfinite separating calculation")
    reachable = norm * radius if radius is not None else (0.0 if norm == 0 else None)
    # Deliberate slack for floating point. This is numerical evidence, not
    # interval arithmetic. Recheck important exclusions at higher precision.
    scale = float((unit.abs() @ (goal.abs() + x.abs() @ weight.double().abs())))
    if radius is not None:
        scale += float(unit.abs() @ torch.linalg.vector_norm(x, dim=1)) * radius
    slack = 128 * torch.finfo(torch.float64).eps * max(1.0, scale) * (len(rows) + states.size(1))
    _require(
        math.isfinite(slack) and (reachable is None or math.isfinite(reachable)), "witness overflow"
    )
    bound = max(0.0, demand - slack) / norm if norm else None
    if bound is not None and not math.isfinite(bound):
        bound = None
    return dict(
        separates=reachable is not None and demand > reachable + slack,
        demand=demand,
        normal_norm=norm,
        reachable=reachable,
        slack=slack,
        minimum_movement=bound,
    )


@torch.no_grad()
def check_witness(weight, states, lower, upper, witness, *, radius=None, tolerance=0.0):
    """Re-evaluate a separating combination from original inputs, ignoring saved scores."""
    lo, hi = _inputs(weight, states, lower, upper, radius, tolerance)
    return _witness(weight, states, lo, hi, radius, tolerance, witness)


def _probe(X, w, chunk):
    z = torch.cat([x.double() @ w.double() for x in X.split(chunk)])
    _require(finite(z), "nonfinite stored drive")
    return z


@torch.no_grad()
def repair(
    weight,
    states,
    lower,
    upper,
    *,
    radius=None,
    tolerance=0.0,
    clearance=0.0,
    max_active=512,
    add_rows=64,
    passes=16,
    iterations=128,
    chunk=4096,
):
    """Search a single row. Convert a failed result into more evidence, never a silent pass.

    lower/upper may be scalars or vectors with -inf/+inf on unconstrained sides.
    radius is the maximum L2 change from weight, checked after storage conversion.
    clearance moves the search target inward, but acceptance always uses the
    caller's original bounds with explicit absolute tolerance. A large hard
    panel may need a larger active set. max_active caps the Gram dimension.
    """
    lo, hi = _inputs(weight, states, lower, upper, radius, tolerance)
    _require(
        all(type(a) is int and a > 0 for a in (max_active, add_rows, passes, iterations, chunk))
        and math.isfinite(clearance)
        and clearance >= 0,
        "invalid repair settings",
    )
    n = len(states)
    device = states.device
    x0 = weight.double()
    prev = _probe(states, weight, chunk)
    start = prev.clone()
    indices = torch.empty(0, device=device, dtype=torch.long)
    seen = torch.zeros(n, device=device, dtype=torch.bool)
    z = x0.new_empty(0)
    trial = weight.clone()
    trace = []
    best = None
    witness = None
    status = "unresolved"
    for r in range(passes + 1):
        miss = torch.maximum(lo - prev, prev - hi).clamp_min(0.0)
        err = float(miss.max())
        size = float((trial.double() - x0).norm())
        _require(math.isfinite(err) and math.isfinite(size), "nonfinite repair state")
        bad = miss > tolerance
        trace.append(
            dict(active=len(indices), max_violation=err, misses=int(bad.sum()), movement=size)
        )
        if not bad.any() and (radius is None or size <= radius):
            return Repair(
                trial.clone(), None, dict(status="accepted", trace=trace, active=indices.tolist())
            )
        if r == passes:
            break
        count = min(add_rows, max_active - len(indices), int((bad & ~seen).sum()))
        if count > 0:
            idx = miss.masked_fill(seen, -1.0).topk(count).indices
            seen[idx] = True
            indices = torch.cat([indices, idx])
            z = torch.cat([z, z.new_zeros(count)])
            h = states[indices].double()
            norms = h.norm(dim=1)
            _require(finite(norms), "constraint scale overflow")
            zero = norms == 0
            if zero.any():
                i = indices[zero][:1]
                cand = Witness(i.cpu(), torch.where(lo[i] > 0, 1.0, -1.0).double().cpu())
                check = _witness(weight, states, lo, hi, radius, tolerance, cand)
                if check["separates"]:
                    return Repair(
                        None,
                        cand,
                        dict(
                            status="incompatible", trace=trace, bound=check, active=indices.tolist()
                        ),
                    )
                break
            normal = h / norms[:, None]
            target_lo = (lo[indices] - start[indices]) / norms
            target_hi = (hi[indices] - start[indices]) / norms
            # A safety inset can help half precision. Avoid squeezing a small
            # interval past its midpoint, and never tighten a certificate.
            inset = torch.minimum((target_hi - target_lo) * 0.5, clearance / norms)
            l = target_lo + inset
            u = target_hi - inset
            gram = normal @ normal.T
        if not len(indices):
            break
        from .dual import solve as solve_dual

        z, _ = solve_dual(gram, l, u, warm=z, iterations=iterations)
        _require(finite(z), "nonfinite dual iterate")
        active = z != 0
        if active.any():
            cand = Witness(indices[active].cpu(), (z[active] / norms[active]).cpu())
            check = _witness(weight, states, lo, hi, radius, tolerance, cand)
            if check["separates"]:
                status = "incompatible" if check["normal_norm"] == 0 else "exceeds_budget"
                return Repair(
                    None,
                    cand,
                    dict(status=status, trace=trace, bound=check, active=indices.tolist()),
                )
            if best is None or (check["minimum_movement"] or 0.0) > (
                best["minimum_movement"] or 0.0
            ):
                witness = cand
                best = check
        val = (x0 + z @ normal).to(weight)
        if not finite(val):
            status = "storage_overflow"
            break
        identical = torch.equal(trial, val)
        trial = val
        prev = _probe(states, trial, chunk)
        if identical and not count:
            status = "stalled" if len(indices) < max_active else "active_limit"
            break
    return Repair(
        None, witness, dict(status=status, trace=trace, bound=best, active=indices.tolist())
    )
