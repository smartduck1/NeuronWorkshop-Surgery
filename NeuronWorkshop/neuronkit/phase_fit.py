"""Separate event detection from content using existing Workshop solvers.

Learn *when* from events versus the entire valid sequence. Learn *which*
only on active events. Do not label the correct task outcome here. Use
independent measurements for recall, location, final answers and leakage.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from .object_store import require
from .systems import finite, RidgeMap
from . import polarity


def _floating(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.is_floating_point()
        and finite(x)
    )


def _checks(x, labels, max_bytes):
    require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and isinstance(labels, torch.Tensor)
        and labels.dtype == torch.long
        and labels.shape == (len(x),)
        and labels.device.type == "cpu"
        and type(max_bytes) is int
        and max_bytes > 0,
        "expected CPU [event,width] and one int64 label per event",
    )
    require(
        20 * x.numel() + 96 * (len(x) + x.size(1)) <= max_bytes and _floating(x),
        "invalid or excessive state matrix",
    )
    require(
        int(labels.min()) >= -1
        and 1 <= int(labels.max()) < min(len(x), 4096)
        and torch.unique(labels[labels >= 0]).numel() == int(labels.max()) + 1,
        "use every phase from zero and -1 for inactive",
    )


class Timed(nn.Module):
    """One shared event gate and a competitive bank for phase.

    The last affine row is the activation signal. The remaining rows
    choose the phase. Two independent bands control event strength and
    abstention on close alternatives. The second threshold can be zero.
    """

    def __init__(self, weight, bias, bands, *, normalize=True):
        super().__init__()
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.device == weight.device
                and v.is_floating_point()
                and finite(v)
                for v in (weight, bias, bands)
            )
            and weight.ndim == 2
            and weight.size(0) >= 3
            and bias.shape == (len(weight),)
            and bands.shape == (2, 2)
            and type(normalize) is bool,
            "bad timed readout",
        )
        for k, v in [("weight", weight), ("bias", bias), ("bands", bands)]:
            self.register_buffer(k, v.detach().float().clone().contiguous())
        require(
            all(finite(v) for v in self.buffers())
            and bool((self.bands[:, 1] > self.bands[:, 0]).all())
            and float(self.bands[1, 0]) >= 0.0,
            "ambiguous bands",
        )
        self.normalize = normalize
        self.evidence = nn.Identity()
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
            "bad timed input",
        )
        with torch.autocast(x.device.type, enabled=False):
            z = F.normalize(x.float(), dim=-1) if self.normalize else x.float()
            v = self.evidence(F.linear(z, self.weight, self.bias))
            hi, order = v[..., :-1].topk(2, dim=-1)
            score = torch.stack([v[..., -1], hi[..., 0] - hi[..., 1]], dim=-1)
            power = ((score - self.bands[:, 0]) / (self.bands[:, 1] - self.bands[:, 0])).clamp(
                0.0, 1.0
            )
            power = torch.where(torch.isfinite(v).all(dim=-1), power.prod(dim=-1), 0.0)
            return torch.zeros_like(v[..., :-1]).scatter(-1, order[..., :1], power[..., None])


@dataclass(frozen=True)
class Fit:
    weight: torch.Tensor
    bias: torch.Tensor
    bands: torch.Tensor
    normalize: bool
    report: dict

    def reader(self):
        return Timed(self.weight, self.bias, self.bands, normalize=self.normalize)


@torch.no_grad()
def content(x, phase, *, ridge=0.01, groups=None, context_weight=1.0, max_bytes=1024**3):
    """Learn phases on active rows, optionally balancing paired contexts.

    Groups index matched prompts across contexts. Let Xc be the group
    means, repeated once per example. Use X-Xc plus context_weight times
    the centered Xc as the design. Zero removes shared offsets, one
    retains all variation. Matched groups must be balanced across phases
    so that this transformation does not change targets. The input at
    inference remains a single feature vector.
    """
    _checks(x, phase, max_bytes)
    n, d = x.shape
    k = int(phase.max()) + 1
    require(
        int(phase.min()) == 0
        and type(ridge) in (int, float)
        and math.isfinite(ridge)
        and ridge > 0.0
        and type(context_weight) in (int, float)
        and 0.0 <= context_weight <= 1.0,
        "expected positive ridge and active phases",
    )
    need = 8 * (n * d * 7 + n * k * 6 + d * k * 3 + 8 * n + 6 * d)
    require(need + 16 * min(n, d) ** 2 <= max_bytes, "excessive phase system")
    y = F.one_hot(phase, k).double()
    t = x.double()
    center = t.mean(0)
    z = t - center
    if groups is not None:
        require(
            isinstance(groups, torch.Tensor)
            and groups.shape == (n,)
            and groups.device == x.device
            and groups.dtype == torch.long,
            "need int64 matched groups",
        )
        idx = groups.unique(return_inverse=True)[1]
        count = int(idx.max()) + 1
        freq = t.new_zeros(count, k).index_add_(0, idx, y)
        require(bool((freq == freq[:, 0:1]).all()), "contexts must have equal counts per phase")
        nuisance = t.new_zeros(count, d).index_add_(0, idx, z).div_(freq.sum(1, keepdim=True))
        z = z + (context_weight - 1.0) * nuisance[idx]
    else:
        require(context_weight == 1.0, "need groups to remove shared offsets")
    target = y.mean(0)
    w = (
        RidgeMap(z, ridge, borrowed=True, precision=torch.float64, max_bytes=max_bytes - need)
        .fit(y - target)
        .T
    )
    return w.float().contiguous(), (target - w @ center).float()


@torch.no_grad()
def learn(
    x,
    labels,
    *,
    ridge=0.01,
    normalize=True,
    groups=None,
    context_weight=1.0,
    share=0.25,
    gap=(0.0, 0.02),
    engine="torch",
    rounds=24,
    add=8,
    steps=320,
    tolerance=1.0e-5,
    max_bytes=1024**3,
):
    """Labels -1 indicate inactive steps, other rows indicate intended phases.

    Fit on training states only. Set share to a fraction of the measured
    separation to leave on each side of the event transition. Requires
    a strictly positive timing gap in stored precision. This is a check
    on training data, not a guarantee for unseen cases or batch shapes.
    """
    _checks(x, labels, max_bytes)
    require(
        int(labels.min()) == -1
        and type(normalize) is bool
        and type(share) in (int, float)
        and 0.0 < share < 0.5
        and isinstance(gap, (tuple, list))
        and len(gap) == 2
        and all(type(t) in (float, int) and math.isfinite(t) for t in gap)
        and 0.0 <= gap[0] < gap[1],
        "need inactive controls and finite, ordered gate settings",
    )
    require(
        groups is None
        or (
            isinstance(groups, torch.Tensor)
            and groups.device == x.device
            and groups.shape == labels.shape
            and groups.dtype == torch.long
        ),
        "group labels must match rows",
    )
    live = labels >= 0
    h = F.normalize(x.float(), dim=1) if normalize else x.float()
    reserve = 8 * (
        h.numel() + len(h) * (int(labels.max()) + 15) + h.size(1) * (int(labels.max()) + 10)
    )
    budget = max_bytes - reserve
    require(budget > 0 and finite(h), "time gate exceeds budget or float32 precision")
    clock = polarity.separate(
        h,
        live,
        rounds=rounds,
        add=add,
        steps=steps,
        tolerance=tolerance,
        engine=engine,
        max_bytes=budget,
    )
    polarity.check(h, live, clock, max_bytes=budget)
    require(clock.floor > 0.0, "failed to separate time events")
    w, b = content(
        h[live],
        labels[live],
        ridge=ridge,
        groups=None if groups is None else groups[live],
        context_weight=context_weight,
        max_bytes=budget,
    )
    weight = torch.cat((w, clock.direction[None]))
    bias = torch.cat((b, b.new_zeros(1)))
    scores = F.linear(h, weight, bias)
    left = float(scores[~live, -1].max())
    right = float(scores[live, -1].min())
    require(right > left and finite(scores), "timing collapsed in stored precision")
    span = (right - left) * share
    bands = h.new_tensor([(left + span, right - span), gap])
    reader = Timed(weight, bias, bands, normalize=normalize)
    activated = reader(x)
    require(
        bool((activated[~live] == 0.0).all())
        and left < float(bands[0, 0])
        and float(bands[0, 1]) < right,
        "no safe threshold in storage",
    )
    choice = scores[live, :-1].argmax(-1)
    report = dict(
        on=right,
        off=left,
        positives=int(live.sum()),
        inactive=int((~live).sum()),
        phase_errors=int((choice != labels[live]).sum()),
        clock=clock.record(),
        fully_active=int((activated[live].amax(1) == 1.0).sum()),
    )
    return Fit(weight, bias, bands, normalize, report)
