"""Learn when a neural transplant should contribute, using matched controls.

Each pair contains equally recognizable input. The first item benefits
from the specialist, the second needs a different behavior. Keep every
pair and every wording family together for leave-group-out diagnostics.
This measures activation risk. It does not grade generated answers.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .object_store import require
from .refits import Omit, reweight_groups
from .systems import finite
from .conduit import Permission


def _matrix(t):
    return isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point() and finite(t)


def _positive(w):
    return type(w) in (int, float) and math.isfinite(w) and w > 0


def summary(scores, wanted, low, high, *, groups=None):
    """Every partial opening on a control counts. Separate uncertain positives."""
    require(
        isinstance(scores, torch.Tensor)
        and scores.ndim == 1
        and scores.is_floating_point()
        and finite(scores)
        and isinstance(wanted, torch.Tensor)
        and wanted.shape == scores.shape
        and wanted.dtype == torch.bool
        and wanted.device == scores.device
        and wanted.any()
        and (~wanted).any()
        and type(low) in (int, float)
        and type(high) in (int, float)
        and math.isfinite(low)
        and math.isfinite(high)
        and low < high,
        "invalid coverage table",
    )
    positive = scores >= high
    opened = scores > low
    risk = opened & ~wanted
    report = dict(
        wanted=int(wanted.sum()),
        quiet=int((~wanted).sum()),
        whole=int((positive & wanted).sum()),
        partial=int((opened & ~positive & wanted).sum()),
        missed=int((~opened & wanted).sum()),
        risk=int(risk.sum()),
        saturated_risk=int((positive & ~wanted).sum()),
        highest_off=float(scores[~wanted].max()),
        lowest_on=float(scores[wanted].min()),
        low=low,
        high=high,
    )
    if groups is not None:
        require(
            isinstance(groups, torch.Tensor)
            and groups.dtype == torch.long
            and groups.device == scores.device
            and groups.shape == scores.shape,
            "need aligned group labels",
        )
        report.update(
            families=int(groups.unique().numel()),
            risk_groups=groups[risk].unique().tolist(),
            delayed_groups=groups[wanted & ~positive].unique().tolist(),
        )
    return report


@dataclass(frozen=True)
class Assessment:
    weight: torch.Tensor
    held: torch.Tensor
    fitted: torch.Tensor
    labels: torch.Tensor
    groups: torch.Tensor
    diagnostics: dict

    def calibrate(self, *, buffer=0.02, width=0.1, guard_training=True):
        """Choose an activation band wholly above observed negative scores.

        Includes whole-family leave-out predictions, and by default full
        in-sample projections. This is a policy choice, not a statistical
        guarantee of safety on new families or on the rest of a decoder.
        """
        require(
            _positive(buffer) and _positive(width) and type(guard_training) is bool,
            "invalid activation band",
        )
        peak = float(self.held[~self.labels].max())
        if guard_training:
            peak = max(peak, float(self.fitted[~self.labels].max()))
        unit = Permission(self.weight, peak + buffer, peak + buffer + width)
        a, b = unit.bounds.tolist()
        require(a > peak, "no safe band after storage")
        return unit, dict(
            held=summary(self.held, self.labels, a, b, groups=self.groups),
            fitted=summary(self.fitted, self.labels, a, b, groups=self.groups),
        )


@torch.no_grad()
def fit(
    on, off, groups, *, ridge=0.1, shared=1.0, rehearsal=None, influence=0.25, max_bytes=1024**3
):
    """Least-squares projection of on/off pairs on +1/-1, with optional rehearsal.

    shared weights the *mean* over a pair. Small positive values favor
    separating the two cases, large ones suppress their common offset.
    rehearsal contains unrelated known positive contexts, kept in every
    diagnostic fit. Never pass duplicates of any tested group that way.
    """
    require(
        _matrix(on)
        and _matrix(off)
        and on.shape == off.shape
        and on.device == off.device
        and isinstance(groups, torch.Tensor)
        and groups.shape == (len(on),)
        and groups.dtype == torch.long
        and groups.device == on.device
        and groups.unique().numel() >= 2
        and _positive(ridge)
        and _positive(shared)
        and _positive(influence)
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid paired design, need at least two groups",
    )
    require(
        rehearsal is None
        or (
            _matrix(rehearsal) and rehearsal.size(1) == on.size(1) and rehearsal.device == on.device
        ),
        "incompatible rehearsal states",
    )
    n, d = on.shape
    count = 2 * n + (0 if rehearsal is None else len(rehearsal))
    estimate = 8 * (6 * count * d + 5 * count**2 + 32 * count + 8 * d)
    require(estimate <= max_bytes, "paired model over budget")
    x = torch.stack([on.double(), off.double()], 1).flatten(0, 1)
    y = x.new_tensor([1.0, -1.0]).repeat(n)[:, None]
    index = torch.arange(n, device=x.device).repeat_interleave(2)
    g = groups.repeat_interleave(2)
    # Reference IDs are remapped before appending extra positive rows.
    order = g.unique(return_inverse=True)[1]
    u, v = reweight_groups(x, y, index, mean_weight=shared)
    if rehearsal is not None:
        additional = rehearsal.double() * math.sqrt(influence)
        u = torch.cat([u, additional])
        v = torch.cat([v, x.new_full((len(additional), 1), math.sqrt(influence))])
        # Singletons here have no effect on the matched-family leave-outs.
        order = torch.cat([order, torch.arange(len(additional), device=u.device) + len(g)])
    model = Omit(u, v, ridge=ridge, max_bytes=max_bytes)
    projected = model.group_predictions(order, max_bytes=max_bytes)[: 2 * n].unflatten(0, (n, 2))
    # Restore original (unweighted) score units within each omitted pair.
    raw = projected + (1.0 / math.sqrt(shared) - 1.0) * projected.mean(1, keepdim=True)
    estimate_held = raw.reshape(-1).clone()
    w = model.weight[:, 0].float().contiguous()
    direct = x @ w.double()
    require(finite(w) and finite(direct) and finite(estimate_held), "nonfinite paired fit")
    stats = dict(
        pairs=n,
        groups=int(g.unique().numel()),
        width=d,
        ridge=ridge,
        shared=shared,
        extra=count - 2 * n,
        influence=influence,
        estimate=estimate,
        reversed=int((raw[:, 0] <= raw[:, 1]).sum()),
        norm=float(w.norm()),
    )
    return Assessment(w, estimate_held, direct, y[:, 0] > 0, g.clone(), stats)
