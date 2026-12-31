"""Add a second firing region without another state-to-phase projection.

All contacts share one matrix, one winning category and one clock. Each
contact defines a lower clock threshold adjusted by the category lead, a
saturation cap, and an optional minimum lead. Combine rates by maximum.
A second contact can restore a missing event. It cannot retract an event
or change the winning category. The repair function excludes those
irreparable trials from its rewards. Verify the realized timing, memory
trace and final answers separately on fresh data.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .object_store import require
from .phase_fit import Timed
from .phase_surface import select
from .phase_intervals import _cpu, _dense
from .cue_confidence import _read, _validate
from .systems import finite


def _strength(signal, gap, bands):
    values = torch.stack((signal, gap), dim=-1)
    return ((values - bands[:, 0]) / (bands[:, 1] - bands[:, 0])).clamp(0.0, 1.0).prod(dim=-1)


class Union(Timed):
    """Multiple scalar activation regions, one shared physical projection."""

    def __init__(self, weight, bias, bands, agreement, *, normalize=True):
        require(
            isinstance(bands, torch.Tensor)
            and bands.ndim == 3
            and 1 <= len(bands) <= 16
            and bands.shape[1:] == (2, 2)
            and isinstance(agreement, torch.Tensor)
            and agreement.shape == (len(bands), 2)
            and agreement.is_floating_point(),
            "invalid contacts",
        )
        super().__init__(weight, bias, bands[0], normalize=normalize)
        self.bands = bands.detach().to(self.weight).clone().contiguous()
        require(
            finite(self.bands)
            and bool((self.bands[:, :, 1] > self.bands[:, :, 0]).all())
            and bool((self.bands[:, 1, 0] >= 0.0).all()),
            "invalid transition bands",
        )
        self.register_buffer("agreement", agreement.detach().to(self.weight).clone())
        for q in self.agreement:
            _validate(q)
        self.strengths = torch.nn.Identity()
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.is_floating_point()
            and x.numel()
            and x.device == self.weight.device
            and self.weight.dtype == torch.float32
            and x.ndim in (2, 3)
            and x.shape[-1] == self.weight.size(1),
            "bad multi-contact input",
        )
        with torch.autocast(x.device.type, enabled=False):
            h = F.normalize(x.float(), dim=-1) if self.normalize else x.float()
            v = self.evidence(F.linear(h, self.weight, self.bias))
            clock, phase = v[..., -1], v[..., :-1]
            candidates, order = phase.topk(2, dim=-1)
            gap = candidates[..., 0] - candidates[..., 1]
            readings = []
            valid = torch.isfinite(v).all(dim=-1) & torch.isfinite(gap)
            for pars, threshold in zip(self.agreement, self.bands):
                signal = clock + torch.minimum(gap, pars[1]) * pars[0]
                valid = valid & torch.isfinite(signal)
                readings.append(_strength(signal, gap, threshold))
            strength = self.strengths(torch.stack(readings, -1)).amax(-1)
            strength = torch.where(valid, strength, 0.0)
            return torch.zeros_like(phase).scatter(-1, order[..., :1], strength[..., None])


@dataclass(frozen=True)
class Addition:
    bands: torch.Tensor
    agreement: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    fixed: torch.Tensor
    impossible: torch.Tensor
    report: dict


@torch.no_grad()
def supplement(
    clock,
    phase,
    labels,
    group,
    prior,
    agreement,
    clocks,
    leads,
    *,
    priority=None,
    compiled=False,
    method="auto",
    max_bytes=512 * 1024**2,
):
    """Add a contact on calibration evidence using phase_surface.select.

    Prior must come from the same projection and the same top category.
    Never mix rival category orders. Protect every successful trial.
    Priority ranks gains among recoverable trials only. Finite grid
    infeasibility or rounding may leave regressions. Inspect 'lost'.
    Returned masks are rebuilt by direct activation in float32.
    """
    require(
        _cpu(clock)
        and clock.dtype == torch.float32
        and clock.ndim == 1
        and len(clock) > 0
        and _cpu(phase)
        and phase.ndim == 2
        and phase.size(0) == len(clock)
        and phase.size(1) > 1
        and phase.dtype == clock.dtype
        and _cpu(prior)
        and prior.shape == phase.shape
        and prior.dtype == phase.dtype
        and _cpu(labels, dtype=torch.long)
        and labels.shape == clock.shape
        and _cpu(agreement)
        and agreement.dtype == clock.dtype
        and _cpu(clocks)
        and clocks.dtype == clock.dtype
        and _cpu(leads)
        and leads.dtype == clock.dtype
        and type(max_bytes) is int
        and max_bytes >= 512 * len(clock) + 64 * phase.numel(),
        "invalid contact inputs",
    )
    n = _dense(group, len(clock))
    priority = torch.ones(n, dtype=torch.long) if priority is None else priority
    require(
        _cpu(priority, dtype=torch.long)
        and priority.shape == (n,)
        and int(priority.min()) >= 0
        and int(priority.max()) * n < 1 << 55
        and int(labels.min()) >= -1
        and int(labels.max()) < phase.size(1)
        and all(finite(z) for z in [clock, phase, prior])
        and bool(((prior >= 0.0) & (prior <= 1.0)).all()),
        "invalid activity or priorities",
    )
    _validate(agreement)
    signal, gap, which = _read(clock, phase, agreement)
    require(finite(gap) and finite(signal), "invalid translated event")
    active = prior.amax(1)
    require(
        bool((prior.gather(1, which[:, None])[:, 0] == active).all())
        and bool(((prior > 0.0).sum(1) <= 1).all()),
        "multiple or different category winners",
    )
    on = labels >= 0
    matches = which == labels

    def trials(bad):
        return torch.bincount(group[bad], minlength=n) == 0

    def passes(strength):
        return trials(torch.where(on, (strength != 1.0) | ~matches, strength != 0.0))

    before = passes(active)
    cannot = ~trials(torch.where(on, (gap <= 0.0) | ~matches, active > 0.0))
    needed = ~(on & matches & (active == 1.0))
    require(bool(needed.any()), "no outstanding events or controls")
    ids, inverse = group[needed].unique(sorted=True, return_inverse=True)
    h = before[ids]
    credit = priority[ids].masked_fill(cannot[ids] | h, 0)
    result = select(
        signal[needed],
        phase[needed],
        labels[needed],
        inverse,
        clocks,
        leads,
        protected=h,
        priority=credit,
        compiled=compiled,
        method=method,
        max_bytes=max_bytes - 512 * len(clock) - 64 * phase.numel(),
    )
    bands = result.bands.float()
    target = _strength(signal, gap, bands)
    after = passes(torch.maximum(active, target))
    predicted = before.clone()
    predicted[ids] = result.passing & ~cannot[ids]
    score = dict(
        trials=n,
        already=int(before.sum()),
        passed=int(after.sum()),
        restored=int((after & ~before).sum()),
        lost=int((before & ~after).sum()),
        irreparable=int(cannot.sum()),
        rounding=int((after != predicted).sum()),
        credit=int(priority[after & ~before].sum()),
        grid=result.report,
    )
    return Addition(bands, agreement.clone(), before, after, after & ~before, cannot, score)
