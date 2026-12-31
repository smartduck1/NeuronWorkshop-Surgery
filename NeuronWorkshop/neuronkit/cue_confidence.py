"""Condition a temporal contact on two pieces of hidden evidence.

Clock and phase separation can compensate for one another up to a cap.
Larger phase leads cannot rescue an arbitrarily weak clock. Close ties
still suppress delivery. The coefficient, cap and transitions are shared
by all input examples, categories and positions. Fit without task answers.
"""

from __future__ import annotations
import torch
from torch.nn import functional as F
from .object_store import require
from .phase_fit import Timed
from .systems import finite


def _inputs(clock, phase, parameters):
    require(
        isinstance(clock, torch.Tensor)
        and clock.ndim in (1, 2)
        and clock.numel()
        and clock.dtype == torch.float32
        and isinstance(phase, torch.Tensor)
        and phase.shape[:-1] == clock.shape
        and phase.size(-1) >= 2
        and phase.dtype == clock.dtype
        and phase.device == clock.device
        and isinstance(parameters, torch.Tensor)
        and parameters.shape == (2,)
        and parameters.device == clock.device
        and parameters.dtype == clock.dtype,
        "invalid phase evidence",
    )


def _validate(parameters):
    require(
        isinstance(parameters, torch.Tensor)
        and parameters.is_floating_point()
        and parameters.shape == (2,)
        and finite(parameters)
        and 0.0 <= float(parameters[0]) <= 1.0e4
        and 0.0 < float(parameters[1]) <= 1.0e4,
        "need a nonnegative slope and a positive cap",
    )


def _read(clock, phase, parameters):
    values, index = phase.topk(2, dim=-1)
    gap = values[..., 0] - values[..., 1]
    translated = clock + torch.minimum(gap, parameters[1]) * parameters[0]
    return translated, gap, index[..., 0]


def shift(clock, phase, parameters):
    """Build the clock vector for phase_surface.select or event_index.Index."""
    _inputs(clock, phase, parameters)
    _validate(parameters)
    s, gap, _ = _read(clock, phase, parameters)
    require(finite(gap) and finite(s), "invalid clock or phase")
    return s


class Agreement(Timed):
    """A two-parameter activation change on an existing learned time reader."""

    def __init__(self, weight, bias, bands, agreement, *, normalize=True):
        super().__init__(weight, bias, bands, normalize=normalize)
        _validate(agreement)
        self.register_buffer("agreement", agreement.detach().to(self.weight).clone())
        _validate(self.agreement)
        self.contact = torch.nn.Identity()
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
            "bad agreement input",
        )
        with torch.autocast(x.device.type, enabled=False):
            h = F.normalize(x.float(), dim=-1) if self.normalize else x.float()
            v = self.evidence(F.linear(h, self.weight, self.bias))
            c, phase = v[..., -1], v[..., :-1]
            _inputs(c, phase, self.agreement)
            t, gap, choice = _read(c, phase, self.agreement)
            joint = self.contact(torch.stack((t, gap), dim=-1))
            power = ((joint - self.bands[:, 0]) / (self.bands[:, 1] - self.bands[:, 0])).clamp(
                0.0, 1.0
            )
            valid = torch.isfinite(v).all(dim=-1) & torch.isfinite(joint).all(dim=-1)
            rate = torch.where(valid, power.prod(dim=-1), 0.0)
            return torch.zeros_like(phase).scatter(-1, choice[..., None], rate[..., None])
