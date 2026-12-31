"""Fit a bounded, bias-free input gate in an existing hidden space.

The only learned object is a stored weight vector. Put a copy on each
relevant SiLU gate row. There is no run-time lookup or routing program.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import RidgeMap, finite
from .bounds import repair


@dataclass(frozen=True)
class Insulation:
    weight: torch.Tensor | None
    report: dict


def _number(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _matrix(x):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and finite(x)
    )


@torch.no_grad()
def measure(x, weight, *, gain=1.0, chunk=4096):
    """Measure ideal linear drive with the rounded weight. No SiLU or kernel emulation."""
    _require(
        _matrix(x)
        and isinstance(weight, torch.Tensor)
        and weight.shape == (x.size(1),)
        and x.device == weight.device
        and weight.is_floating_point()
        and finite(weight)
        and _number(gain)
        and type(chunk) is int
        and chunk > 0,
        "invalid gate or examples",
    )
    v = weight.double() * gain
    y = torch.cat([part.double() @ v for part in x.split(chunk)])
    _require(finite(y), "drive overflow")
    return y


@torch.no_grad()
def design(
    active,
    quiet,
    *,
    low=12.0,
    high=80.0,
    off=32.0,
    gain=1.0,
    ridge=0.1,
    reserve=0.5,
    dtype=None,
    max_norm=None,
    limit=768,
    chunk=2048,
    max_bytes=1024**3,
    passes=20,
    iterations=384,
):
    """Learn a row with active drives in [low, high] and quiet drives <= -off.

    Fit on calibration rows only. Ridge targets favor the interior. Then
    solve only violated bounds, accounting for the requested storage type.
    gain is the actual multiplier used after the projection. max_norm limits
    the effective vector after multiplication by gain. Radii describe L2
    perturbations to these calibration rows for this one linear operation
    in ideal arithmetic. They do not certify a model or new examples.

    The workspace check counts major explicit tensors, excluding inputs,
    allocator caches, backend scratch space and Python report objects.
    """
    _require(
        _matrix(active)
        and _matrix(quiet)
        and active.dtype == quiet.dtype
        and active.device == quiet.device
        and active.size(1) == quiet.size(1),
        "need finite active and quiet vectors in the same coordinates",
    )
    dtype = active.dtype if dtype is None else dtype
    _require(
        all(_number(a) for a in (low, high, off, gain, ridge, reserve))
        and (max_norm is None or _number(max_norm))
        and high - low > 2 * reserve
        and all(type(v) is int and v > 0 for v in (limit, chunk, max_bytes, passes, iterations))
        and dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "invalid gate parameters",
    )
    n, d = len(active) + len(quiet), active.size(1)
    cap = min(n, limit)
    estimate = 8 * (
        2 * n * d
        + 6 * min(n, d) ** 2
        + 40 * n
        + 12 * cap**2
        + 8 * cap * d
        + 3 * min(chunk, n) * d
        + 24 * d
    )
    _require(estimate <= max_bytes, "gate design exceeds workspace")
    source = torch.cat((active, quiet))
    bounds = torch.full((n, 2), -torch.inf, device=active.device, dtype=torch.float64)
    bounds[: len(active), 0] = low / gain
    bounds[: len(active), 1] = high / gain
    bounds[len(active) :, 1] = -off / gain
    target = bounds[:, 1].clone()
    target[: len(active)] = ((low + high) / 2) / gain
    target[len(active) :] *= 1.75
    _require(
        finite(target)
        and bool((bounds[: len(active), 0] > 0).all())
        and bool((target[len(active) :] < 0).all()),
        "gate targets out of range",
    )
    fit = RidgeMap(source, ridge, borrowed=True, max_bytes=max_bytes)
    seed = fit.fit(target).to(dtype)
    del fit
    _require(finite(seed), "initial gate overflow")
    answer = repair(
        seed,
        source,
        bounds[:, 0],
        bounds[:, 1],
        clearance=reserve / gain,
        add_rows=min(128, cap),
        max_active=cap,
        passes=passes,
        iterations=iterations,
        chunk=chunk,
    )
    record = dict(
        active=len(active),
        quiet=len(quiet),
        width=d,
        gain=gain,
        estimate=estimate,
        status=answer.report["status"],
        solve=answer.report,
    )
    if answer.weight is None:
        return Insulation(None, record)
    w = answer.weight
    z = measure(source, w, gain=gain, chunk=chunk)
    opening = float(z[: len(active)].min())
    top = float(z[: len(active)].max())
    closing = float(z[len(active) :].max())
    norm = float(w.double().norm()) * gain
    _require(norm > 0 and math.isfinite(norm), "invalid realized gate norm")
    record.update(
        minimum=opening,
        maximum=top,
        leakage=closing,
        norm=norm,
        sign_radius=min(opening, -closing) / norm,
        slack_radius=max(0.0, min(opening - low, high - top, -off - closing) / norm),
    )
    if opening < low or top > high or closing > -off:
        record.update(status="storage")
        return Insulation(None, record)
    if max_norm is not None and norm > max_norm:
        record.update(status="radius")
        return Insulation(None, record)
    return Insulation(w.detach().clone(), record)
