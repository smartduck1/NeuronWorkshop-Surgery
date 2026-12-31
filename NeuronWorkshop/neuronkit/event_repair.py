"""Repair timing and phase selection in one existing projection.

Turn an active class constraint into two one-sided bounds around the
midpoint of the old correct and strongest wrong class scores. A separate
row enforces event presence on every recorded token. This sufficient
condition can reject a feasible joint solution. A failure is evidence
about this construction only. No responses or token IDs are required.
Use a new evaluation split if calibration includes development failures.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
import math
from .bounds import repair
from .object_store import require
from .systems import finite
from .phase_fit import Timed


@dataclass(frozen=True)
class Result:
    weight: torch.Tensor | None
    bias: torch.Tensor
    bands: torch.Tensor
    report: dict
    normalize: bool

    def reader(self):
        require(self.weight is not None, "no verified timing repair")
        return Timed(self.weight, self.bias, self.bands, normalize=self.normalize)


@torch.no_grad()
def fit(
    weight,
    bias,
    states,
    labels,
    *,
    cut,
    clock=0.003,
    phase=0.02,
    inset=0.0001,
    normalize=True,
    radius=None,
    iterations=1024,
    passes=12,
    limit=512,
    max_bytes=3 * 1024**3,
):
    """Fit a shared projection on a flat token panel using bounds.repair.

    Use -1 for no event and a zero-based phase index for all other rows.
    Choose cut on calibration data. clock is the requested distance on
    either side. phase is the required winning lead. radius caps each row
    movement separately. Only a completely verified matrix is returned.
    """
    require(
        isinstance(states, torch.Tensor)
        and states.ndim == 2
        and min(states.shape) > 0
        and states.is_floating_point()
        and type(normalize) is bool,
        "need a nonempty floating state matrix",
    )
    n, d = states.shape
    require(
        all(
            isinstance(t, torch.Tensor) and t.device == states.device
            for t in (weight, bias, labels)
        )
        and weight.ndim == 2
        and weight.size(1) == d
        and len(weight) >= 3
        and bias.shape == (len(weight),)
        and weight.dtype == bias.dtype == torch.float32
        and labels.dtype == torch.long
        and labels.shape == (n,)
        and int(labels.min()) == -1
        and int(labels.max()) >= 0
        and int(labels.max()) < len(weight) - 1,
        "need matching float32 readout, int64 phases and controls",
    )
    require(
        all(type(z) in (int, float) and math.isfinite(z) for z in (cut, clock, phase, inset))
        and min(clock, phase, inset) > 0
        and all(type(v) is int and v > 0 for v in (limit, passes, iterations, max_bytes)),
        "invalid margin or work bound",
    )
    k = len(weight) - 1
    c = min(limit, n)
    require(
        4 * n * d * 3 + 128 * n * (k + 6) + 96 * d * (c + k + min(4096, n)) + 64 * c * c
        <= max_bytes,
        "timing fit exceeds memory budget",
    )
    require(all(finite(t) for t in (states, weight, bias)), "nonfinite calibration values")
    x = F.normalize(states.float(), dim=1) if normalize else states.float()
    b = bias.clone()
    bands = weight.new_tensor([[cut - clock * 0.5, cut + clock * 0.5], [0.0, phase * 0.5]])
    original = Timed(weight, b, bands, normalize=normalize)
    active = labels >= 0
    on = labels[active]
    live = x[active]
    with torch.autocast(x.device.type, enabled=False):
        values = F.linear(live, weight[:k], b[:k])
    wanted = values.gather(1, on[:, None]).squeeze(1)
    values.scatter_(1, on[:, None], -torch.inf)
    competitor = values.amax(1)
    center = (wanted.double() + competitor.double()) * 0.5
    require(finite(center), "phase score overflow")
    original_bad = int((wanted <= competitor).sum())

    def errors(v):
        correct = labels[:, None] == torch.arange(k, device=x.device)[None, :]
        return int((v != correct.float()).any(1).sum())

    report = dict(
        rows=n,
        events=int(active.sum()),
        phase_conflicts=original_bad,
        incorrect_initial=errors(original(states)),
        changes=[],
    )
    outputs = []
    for index in range(k + 1):
        if index == k:
            features = x
            level = x.new_full((n,), cut, dtype=torch.float64) - b[index].double()
            lo = torch.where(active, level + clock, -torch.inf)
            hi = torch.where(active, torch.inf, level - clock)
        else:
            features = live
            level = center - b[index].double()
            lo = torch.where(on == index, level + phase * 0.5, -torch.inf)
            hi = torch.where(on == index, torch.inf, level - phase * 0.5)
        candidate = repair(
            weight[index],
            features,
            lo,
            hi,
            radius=radius,
            clearance=inset,
            iterations=iterations,
            max_active=limit,
            passes=passes,
        )
        report["changes"].append(candidate.report)
        if candidate.weight is None:
            report.update(status="unresolved", failed_row=index)
            return Result(None, b, bands, report, normalize)
        outputs.append(candidate.weight)
    w = torch.stack(outputs)
    final = Timed(w, b, bands, normalize=normalize)
    failed = errors(final(states))
    with torch.autocast(x.device.type, enabled=False):
        scores = F.linear(x, w, b)
    event = scores[:, -1]
    v = scores[active, :-1].clone()
    own = v.gather(1, on[:, None]).squeeze(1)
    v.scatter_(1, on[:, None], -torch.inf)
    gap = (own - v.amax(1)).amin()
    clearance = torch.where(active, event - cut, cut - event).amin()
    ok = finite(scores) and failed == 0 and float(gap) >= phase and float(clearance) >= clock
    report.update(
        status="verified" if ok else "storage_check_failed",
        incorrect_final=failed,
        min_lead=float(gap),
        min_clock_distance=float(clearance),
        scalars=int((w != weight).sum()),
        movement=float((w.double() - weight.double()).norm()),
    )
    return Result(w if ok else None, b, bands, report, normalize)
