"""A separation test for several cooperating, monotone neural gates.

All signs and relative units must be set using calibration evidence.
A positive example must clear every upper endpoint. A negative needs
only one closed gate. If no rectangle exists, report the observations
that block it. Those are candidates for another input direction.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn
from .stateflow import _tensor
from .object_store import require
from .systems import finite


class All(nn.Module):
    """Calibrated soft AND on the last dimension. Output is [...,1]."""

    def __init__(self, bands):
        super().__init__()
        require(_tensor(bands, 2) and bands.size(1) == 2, "invalid bands")
        b = bands.float().detach().clone().contiguous()
        require(
            finite(b) and finite(b[:, 1] - b[:, 0]) and (b[:, 1] > b[:, 0]).all(),
            "indistinct endpoints",
        )
        self.register_buffer("bands", b)
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.is_floating_point()
            and x.ndim >= 1
            and x.numel()
            and x.size(-1) == len(self.bands)
            and x.device == self.bands.device
            and self.bands.dtype == torch.float32,
            "bad gate inputs",
        )
        lo, hi = self.bands.unbind(1)
        return ((x.float() - lo) / (hi - lo)).clamp(0.0, 1.0).prod(-1, keepdim=True)


@dataclass(frozen=True)
class Result:
    bands: torch.Tensor | None
    positive: torch.Tensor
    blocker: int
    conflicts: torch.Tensor
    report: dict

    def module(self):
        require(self.bands is not None, "no certified conjunction")
        return All(self.bands)


@torch.no_grad()
def calibrate(x, desired, scale, *, reserve=0.25, minimum=0.0, max_bytes=256 * 1024**2):
    """Fit [rows,signals] in exact inference storage, then verify hard support.

    h is the coordinate-wise minimum positive row, s the scale vector.
    A negative n can be excluded at distance g if max_j((h-n)/s)_j
    is at least g. The smallest such maximum determines the worst
    margin. Split the available gap between both safety regions and the
    transition bands. This computes the bound without enumerating grids.
    The certificate covers the supplied rows only. Check new full runs.
    """
    require(
        _tensor(x, 2)
        and isinstance(desired, torch.Tensor)
        and desired.dtype == torch.bool
        and desired.shape == (len(x),)
        and desired.any()
        and (~desired).any()
        and _tensor(scale, 1)
        and (scale > 0).all()
        and scale.shape == (x.size(1),)
        and scale.device == desired.device == x.device
        and all(type(v) in (int, float) and math.isfinite(v) for v in (reserve, minimum))
        and 0.0 < reserve < 0.5
        and minimum >= 0.0
        and type(max_bytes) is int,
        "invalid gate calibration",
    )
    n, d = x.shape
    estimate = 8 * (8 * n * d + 12 * n + 5 * d)
    require(max_bytes >= estimate, "gate fit exceeds budget")
    a = x.float().double()
    units = scale.double()
    require(finite(a), "inputs exceed fp32 range")
    pos = desired.nonzero().flatten()
    neg = (~desired).nonzero().flatten()
    high, idx = a[pos].min(0)
    score = ((high - a[neg]) / units).amax(dim=1)
    require(finite(score), "unsafe calibration scale")
    gap, index = score.min(0)
    samples = neg[score <= minimum]
    info = dict(
        rows=n,
        positive=len(pos),
        negative=len(neg),
        columns=d,
        gap=float(gap),
        estimate=estimate,
        reserve=reserve,
        minimum=minimum,
        conflicts=len(samples),
        status="infeasible",
    )
    bands = None
    if not len(samples):
        raw = torch.stack(
            [high - (1.0 - reserve) * units * gap, high - reserve * units * gap], 1
        ).float()
        info.update(status="needs_precision")
        if finite(raw) and finite(raw[:, 1] - raw[:, 0]) and (raw[:, 0] < raw[:, 1]).all():
            y = All(raw)(x).flatten()
            inside = (a[pos] - raw[:, 1]).div(units).amin()
            outside = (raw[:, 0] - a[neg]).div(units).amax(1).amin()
            clearance = float(torch.minimum(inside, outside))
            if torch.equal(y, desired.float()) and clearance > 0:
                bands = raw
                info.update(status="verified", clearance=clearance)
    return Result(bands, pos[idx], int(neg[index]), samples, info)


@dataclass(frozen=True)
class Patch:
    weight: torch.Tensor | None
    selected: torch.Tensor
    report: dict


@torch.no_grad()
def refine(
    weight,
    states,
    desired,
    other,
    band,
    *,
    offset=0.0,
    margin=0.0,
    radius=None,
    max_bytes=1024**3,
    iterations=256,
):
    """Correct a single neural direction in a multi-signal gate.

    other is a [rows] vector of actual fixed gate activations in [0,1].
    desired is Boolean. Ignore only negatives already fully blocked.
    Return no weight if even one required positive is blocked by a
    fixed signal. band and margin are expressed in projection units,
    including offset. This routine links the conjunction test, observed
    counterexamples, bounded repair and an independent fp32 replay.
    """
    from .bounds import repair

    require(
        _tensor(weight, 1)
        and _tensor(states, 2)
        and _tensor(other, 1)
        and isinstance(desired, torch.Tensor)
        and desired.dtype == torch.bool
        and desired.any()
        and (~desired).any()
        and weight.device == states.device == desired.device == other.device
        and states.size(1) == len(weight)
        and desired.shape == other.shape == (len(states),)
        and weight.dtype in (torch.float32, torch.float64)
        and other.min() >= 0.0
        and other.max() <= 1.0
        and type(band) in (tuple, list)
        and len(band) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in (*band, offset, margin))
        and band[0] < band[1]
        and margin >= 0.0
        and type(max_bytes) is int
        and type(iterations) is int
        and iterations > 0
        and (
            radius is None
            or type(radius) in (float, int)
            and math.isfinite(radius)
            and radius >= 0.0
        ),
        "invalid gate correction",
    )
    lo, hi = band
    limits = weight.new_tensor([lo, hi, offset, margin], dtype=torch.float32)
    require(finite(limits) and limits[1] > limits[0], "collapsed fp32 calibration")
    selected = (desired | (other > 0.0)).nonzero().flatten()
    miss = (desired & (other < 1.0)).nonzero().flatten()
    v = states.size(1)
    count = len(selected)
    estimate = 8 * (
        len(states) * 13 + count * (v + 30) + min(count, 4096) * v * 2 + min(count, 512) ** 2 * 12
    )
    require(estimate <= max_bytes, "correction exceeds budget")
    meta = dict(rows=len(states), selected=count, estimate=estimate, blocked=len(miss))
    if miss.numel():
        return Patch(None, selected, dict(**meta, status="blocked_elsewhere", example=int(miss[0])))
    a = states[selected]
    mask = desired[selected]
    low = torch.full((len(a),), -torch.inf, device=weight.device, dtype=torch.double)
    high = -low
    low[mask] = hi - offset + margin
    high[~mask] = lo - offset - margin
    unit = repair(
        weight,
        a,
        low,
        high,
        radius=radius,
        clearance=max(1.0e-6, 0.02 * (hi - lo)),
        iterations=iterations,
    )
    record = dict(**meta, fit=unit.report, status="unresolved")
    if unit.weight is None:
        return Patch(None, selected, record)
    w = unit.weight
    with torch.autocast(states.device.type, enabled=False):
        response = torch.cat([z.float() @ w.float() for z in a.split(4096)]) + limits[2]
        if not finite(response):
            return Patch(None, selected, dict(record, status="overflow"))
        value = ((response - limits[0]) / (limits[1] - limits[0])).clamp(0.0, 1.0)
        wrong = (value != mask.float()).nonzero().flatten()
        if len(wrong):
            return Patch(
                None,
                selected,
                dict(record, status="replay_failed", example=int(selected[wrong[0]])),
            )
    return Patch(
        w,
        selected,
        dict(record, status="verified", distance=float((weight.double() - w.double()).norm())),
    )
