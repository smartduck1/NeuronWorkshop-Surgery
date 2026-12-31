"""Search joint edits in a small span and protect individual observations.

Rows of W are physical neurons. For every case require a <= D W x <= b,
where D is a fixed linear readout, optionally the identity. Candidate tensors
are alternative entire W's. Each alternative contributes one direction, with
one shared coefficient for all its cells. Only a [cases * outputs, edits]
response table is factored. Verify again through the original network.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .bands import Bands
from .graft import _require
from .systems import finite
from .wire_search import scan_row


@dataclass(frozen=True)
class Mixture:
    weight: torch.Tensor | None
    coefficients: torch.Tensor | None
    before: torch.Tensor
    after: torch.Tensor | None
    required: torch.Tensor
    report: dict


def _bound(x, like):
    y = torch.as_tensor(x, dtype=torch.float64, device=like.device)
    _require(y.ndim == 0 or y.shape == like.shape, "bound must be scalar or [cases, outputs]")
    return y.expand_as(like)


def _check(x, dims):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == dims
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and finite(x)
    )


@torch.no_grad()
def combine(
    weight,
    candidates,
    states,
    lower,
    upper,
    *,
    readout=None,
    required=None,
    ridge=0.001,
    clearance=0.0,
    steps=128,
    rounds=2,
    limit=8.0,
    max_bytes=512 * 1024**2,
):
    """Return a strictly improving feasible *proposal* or no weight.

    Candidates [options, channels, features] are absolute weights in the
    original dtype. Cases must be aligned, including duplicates or replays.
    By default protect every individually passing scalar, even in a case
    that failed on another output. Override with a Boolean [cases, outputs]
    mask. Count a gain only if all outputs are in range. Bounds are inclusive.

    Try the joint constrained solve, then greedily intersect single-direction
    intervals if necessary. Coefficients may extrapolate up to ±limit. No
    guarantee of finding every feasible solution. All accepted results are
    cast to storage precision before the final float64 response check.
    max_bytes limits the principal design and scratch, excluding inputs,
    results and vendor workspace.
    """
    _require(
        _check(weight, 2)
        and _check(states, 2)
        and _check(candidates, 3)
        and candidates.shape[1:] == weight.shape
        and candidates.dtype == weight.dtype
        and states.size(1) == weight.size(1)
        and states.device == candidates.device == weight.device
        and (
            readout is None
            or (
                _check(readout, 2)
                and readout.size(1) == len(weight)
                and readout.device == weight.device
            )
        ),
        "invalid weights, states or readout",
    )
    _require(
        all(type(v) is int and v > 0 for v in (steps, max_bytes))
        and type(rounds) is int
        and 0 <= rounds <= 100
        and all(type(v) in (int, float) and math.isfinite(v) for v in (limit, ridge, clearance))
        and limit > 0
        and ridge > 0
        and clearance >= 0,
        "invalid search policy",
    )
    n, k, d = len(states), len(candidates), weight.size(1)
    o = len(weight) if readout is None else len(readout)
    # Never allocate an implicit dense identity. Materialize states once.
    need = 8 * (
        states.numel()
        + 4 * weight.numel()
        + 2 * k * weight.numel()
        + o * len(weight) * (readout is not None)
        + o * d * k
        + n * o * (3 * k + 32)
        + 4 * min(n * o, k) ** 2
    )
    _require(need <= max_bytes, "response design exceeds budget")
    x = states.double()
    ori = weight.double()
    read = None if readout is None else readout.double()

    def drives(w):
        return x @ (w if read is None else read @ w).T

    base = drives(ori)
    _require(finite(base), "initial response overflow")
    lo, hi = _bound(lower, base), _bound(upper, base)
    _require(
        ((lo <= hi) & (lo < torch.inf) & (hi > -torch.inf)).all(), "invalid response intervals"
    )

    def success(v):
        return (lo <= v) & (v <= hi)

    before = success(base)
    guard = before if required is None else required
    _require(
        isinstance(guard, torch.Tensor)
        and guard.dtype == torch.bool
        and guard.shape == base.shape
        and guard.device == base.device,
        "invalid required mask",
    )
    passed = before.all(1)
    prior = int(passed.sum())
    report = dict(
        rows=n,
        outputs=o,
        edits=k,
        required=int(guard.sum()),
        baseline=prior,
        design_bytes=n * o * k * 8,
        estimated_bytes=need,
        attempts=[],
        best=prior,
        status="unchanged",
    )
    result = Mixture(None, None, before, None, guard.clone(), report)
    if prior == n:
        return result
    delta = candidates.double() - ori
    effects = delta if read is None else read @ delta
    response = (x @ effects.flatten(0, 1).T).view(n, k, o).transpose(1, 2).contiguous()
    _require(finite(response), "response overflow")
    zero = x.new_zeros(k)
    trace = report["attempts"]

    def trial(c, kind):
        nonlocal result
        tag = dict(method=kind)
        trace.append(tag)
        if not finite(c) or c.abs().max() > limit:
            tag["status"] = "coefficient_limit"
            return None
        stored = (ori + (c @ delta.flatten(1)).view_as(ori)).to(weight)
        y = drives(stored.double())
        if not finite(stored) or not finite(y):
            tag["status"] = "overflow"
            return None
        hit = success(y)
        score = int(hit.all(1).sum())
        bad = int((~hit & guard).sum())
        tag.update(score=score, violations=bad, status="blocked" if bad else "checked")
        if bad or score <= report["best"]:
            return None
        report.update(
            best=score,
            status="accepted",
            method=kind,
            won=int((~passed & hit.all(1)).sum()),
            lost=int((passed & ~hit.all(1)).sum()),
            peak_change=float((stored.double() - ori).abs().max()),
        )
        result = Mixture(stored, c.clone(), before, hit, guard.clone(), report)
        return y

    model = Bands(response.flatten(0, 1), ridge=ridge, max_bytes=max_bytes)
    s = model.solve(
        zero[None],
        (lo - base).reshape(-1, 1),
        (hi - base).reshape(-1, 1),
        clearance=clearance,
        steps=steps,
        check_every=min(12, steps),
    )
    report["solver"] = s.report
    if s.weight is not None:
        trial(s.weight[0], "joint")
    if report["best"] == n or not rounds:
        return result
    # Intersect all output intervals per case. Every accepted step gets
    # re-evaluated as a new edit from the original, with one final rounding.
    # Do not accumulate quantization errors across rounds.
    remaining = max_bytes - need
    if remaining < n * o * 288 + 2048:
        report["fallback"] = "insufficient_workspace"
        return result
    c = zero
    for _ in range(rounds):
        v = base + (response @ c)
        a = scan_row(
            c,
            response.transpose(0, 1),
            lo.T,
            hi.T,
            origin=v.T,
            required=guard.T,
            radius=limit + c.abs(),
            center=True,
            max_bytes=remaining,
        )
        moved = False
        for j in a.ranking(improve=False).tolist():
            if a.count[j] <= report["best"]:
                break
            step = c.clone()
            step[j] = a.values[j].clamp(-limit, limit)
            if trial(step, "interval") is not None:
                c = step
                moved = True
                break
        if not moved or report["best"] == n:
            break
    return result
