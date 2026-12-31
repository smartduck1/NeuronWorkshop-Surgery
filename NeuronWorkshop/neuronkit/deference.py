"""Teach an existing route when to defer to the original response.

The training labels are compatibility measurements from development
examples, such as a supported instruction AND a compatible response
family. Fit each test simultaneously. Protect earlier calibration rows
by setting the full-strength edge below the weakest protected score.
At inference the only input is a hidden vector. This can reduce a
permission already granted, never grant it to a blocked connection.
Check new families, actual replies and finite precision after fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .systems import RidgeMap, finite
from .object_store import require
from .stateflow import _tensor


def _amount(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


class Defer(nn.Module):
    """Wrap a permission module with an intersection of learned bands.

    Use the new module in place of a controller, retaining the original
    object for rollback. Keep these small evidence weights in float32.
    The wrapped module must return finite probabilities in [0, 1].
    """

    def __init__(self, original, weight, limits):
        super().__init__()
        require(
            isinstance(original, nn.Module)
            and not original.training
            and _tensor(weight, 2)
            and _tensor(limits, 2)
            and limits.shape == (len(weight), 2)
            and weight.device == limits.device,
            "need an evaluation controller and aligned evidence bands",
        )
        self.original = original
        self.register_buffer("weight", weight.detach().float().contiguous().clone())
        self.register_buffer("limits", limits.detach().float().contiguous().clone())
        require(
            finite(self.weight)
            and finite(self.limits)
            and (self.weight.abs().amax(1) > 0.0).all()
            and (self.limits[:, 1] > self.limits[:, 0]).all(),
            "unrepresentable direction or band",
        )
        self.evidence = nn.Identity()
        # Do not call eval() recursively on a caller-owned module.
        self.evidence.eval()
        self.training = False

    def allowance(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.is_floating_point()
            and x.numel()
            and x.shape[-1] == self.weight.size(1)
            and x.device == self.weight.device
            and self.weight.dtype == self.limits.dtype == torch.float32,
            "bad hidden evidence",
        )
        with torch.autocast(x.device.type, enabled=False):
            a, b = self.limits.unbind(1)
            strength = ((F.linear(x.float(), self.weight) - a) / (b - a)).clamp(0.0, 1.0)
            return self.evidence(strength).amin(-1, keepdim=True)

    def forward(self, x):
        cap = self.allowance(x)
        p = self.original(x)
        require(
            isinstance(p, torch.Tensor)
            and p.shape == cap.shape
            and p.device == cap.device
            and p.is_floating_point(),
            "original controller must return one probability per step",
        )
        return torch.minimum(p, cap.to(p.dtype))


@dataclass(frozen=True)
class Plan:
    weight: torch.Tensor
    limits: torch.Tensor
    report: dict

    def bind(self, original):
        return Defer(original, self.weight, self.limits)


@torch.no_grad()
def fit(states, compatible, protected, *, ridge=0.03, reserve=0.06, ramp=0.05, max_bytes=1 << 30):
    """Fit from [n,d] states, [n,k] booleans and [p,d] protected states.

    Each label column must contain both classes. True means compatible.
    A single False can limit activity. Use development states only.
    The protected set defines thresholds and is not a held-out test.
    ridge is relative to mean centered row energy. reserve and ramp
    are absolute units on the fitted -1 to +1 scale. max_bytes covers
    the two dense factor matrices, excluding inputs and work buffers.
    """
    require(
        _tensor(states, 2)
        and _tensor(protected, 2)
        and protected.shape[1] == states.shape[1]
        and isinstance(compatible, torch.Tensor)
        and compatible.dtype == torch.bool
        and compatible.layout == torch.strided
        and compatible.ndim == 2
        and compatible.numel()
        and len(compatible) == len(states)
        and states.device == protected.device == compatible.device
        and compatible.any(0).all()
        and (~compatible).any(0).all(),
        "need mixed labels and aligned states",
    )
    require(
        all(map(_amount, (ridge, reserve, ramp))) and type(max_bytes) is int and max_bytes > 0,
        "invalid damping, reserve, ramp or memory budget",
    )
    side = min(states.shape)
    require(16 * side * side <= max_bytes, "factor and Gram exceed max_bytes")
    x = states.detach().double()
    mu = x.mean(0)
    x = x - mu
    y = compatible.double().mul_(2.0).sub_(1.0)
    c = y.mean(0)
    energy = float(x.square().sum() / len(x))
    require(energy > 0 and math.isfinite(energy * ridge), "degenerate evidence")
    system = RidgeMap(x, energy * ridge, borrowed=True, max_bytes=max_bytes)
    w = system.fit(y - c).T.float().contiguous()
    require(finite(w) and (w.abs().amax(1) > 0).all(), "constant criterion")
    with torch.autocast(x.device.type, enabled=False):
        minimum = F.linear(protected.float(), w).amin(0)
        require(finite(minimum), "invalid protected score")
        top = minimum - reserve
        band = torch.stack([top - ramp, top], dim=1)
        require(
            finite(band) and (minimum > top).all() and (top > band[:, 0]).all(),
            "reserve or ramp lost to rounding",
        )
        dots = F.linear(states.float(), w)
        require(finite(dots), "invalid fitted score")
        evidence = (dots - band[:, 0]) / (top - band[:, 0])
        cap = evidence.clamp(0.0, 1.0).amin(1)
        pos = compatible.all(1)
        origin = mu @ w.double().T - c
        require(finite(origin), "invalid response offsets")
    report = dict(
        observations=len(states),
        criteria=len(w),
        protected=len(protected),
        compatible=int(pos.sum()),
        limited=int((pos & (cap < 1)).sum()),
        blocked=int((~pos & (cap == 0)).sum()),
        passed=int((~pos & (cap > 0)).sum()),
        per_test=[int(i) for i in (evidence <= 0).sum(0)],
        protected_floor=(minimum.double() - origin).tolist(),
        geometry=system.describe(),
    )
    return Plan(w, band, report)
