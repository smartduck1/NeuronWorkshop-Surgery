"""Limit extra travel along a learned direction using held-out trajectories.

For output x + a*d and target y the quadratic-optimal coefficient is
q = dot(y-x,d) / dot(d,d). Increasing a to b cannot increase squared
error if a <= b and (a+b)/2 <= q. Bound b using an externally measured
lower estimate for q. The bound is exact for the real-valued affine
model when the lower estimate holds. Sampling, distribution shift,
nonlinear caps and storage rounding all require new measurements.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .object_store import require
from .systems import finite


def _ok(x):
    return isinstance(x, torch.Tensor) and x.is_floating_point() and x.ndim >= 1 and finite(x)


@dataclass(frozen=True)
class Targets:
    optimum: torch.Tensor
    energy: torch.Tensor
    usable: torch.Tensor

    def difference(self, a, b):
        """Predicted increase in squared loss. Positive values are worse."""
        require(
            all(
                _ok(z) and z.device == self.optimum.device and z.shape == self.optimum.shape
                for z in [a, b]
            ),
            "invalid old or new strengths",
        )
        v = (b.double() - a.double()) * (a.double() + b.double() - 2.0 * self.optimum) * self.energy
        require(finite(v), "nonfinite quadratic change")
        return v


@torch.no_grad()
def measure(current, direction, goal, *, min_energy=0.0, max_bytes=512 * 1024**2):
    """All axes after the first are features. Record zero-energy rows explicitly."""
    require(
        _ok(current)
        and current.ndim >= 2
        and all(
            _ok(z) and z.shape == current.shape and z.device == current.device
            for z in (direction, goal)
        )
        and type(min_energy) in (int, float)
        and math.isfinite(min_energy)
        and min_energy >= 0.0
        and type(max_bytes) is int
        and max_bytes >= 8 * (current.numel() * 6 + len(current) * 16),
        "invalid direction study",
    )
    d = direction.double().flatten(1)
    energy = d.square().sum(1)
    valid = energy > min_energy
    signal = ((goal.double() - current.double()).flatten(1) * d).sum(1)
    q = signal / torch.where(energy > 0.0, energy, 1.0)
    require(all(finite(z) for z in [signal, energy, q]), "nonfinite coefficient")
    return Targets(q, energy, valid)


@dataclass(frozen=True)
class Bound:
    lower: float
    profiles: dict
    coverage: float

    def mechanism(self):
        return Limit(self.lower)


def calibrate(measurements, groups, *, coverage=0.99, minimum=16):
    """Take the lowest empirical lower quantile across calibration groups.

    Coverage is an in-sample fraction per group. No independence or future
    probability claim is made. Group IDs should represent the nuisance
    conditions your application needs to withstand. Zero-energy examples
    do not contribute a coefficient, but their counts remain in the audit.
    """
    require(
        isinstance(measurements, Targets)
        and isinstance(groups, torch.Tensor)
        and groups.dtype == torch.long
        and groups.ndim == 1
        and groups.shape == measurements.optimum.shape
        and groups.device == measurements.optimum.device
        and type(coverage) in (int, float)
        and 0.0 < coverage <= 1.0
        and type(minimum) is int
        and minimum > 0
        and finite(measurements.optimum),
        "invalid calibration or groups",
    )
    summary = {}
    order, index = torch.sort(groups, stable=True)
    good = measurements.usable[index]
    values = measurements.optimum[index]
    where, counts = torch.unique_consecutive(order, return_counts=True)
    lo = 0
    for label, count in zip(where.tolist(), counts.tolist()):
        q = values[lo : lo + count][good[lo : lo + count]].sort().values
        lo += count
        require(len(q) >= minimum, "too few usable trajectories in a group")
        need = math.ceil(coverage * len(q))
        bound = float(q[len(q) - need])
        summary[str(label)] = dict(
            lower=bound,
            minimum=float(q[0]),
            highest=float(q[-1]),
            median=float(q.median()),
            usable=len(q),
            count=count,
            covered=int((q >= bound).sum()),
        )
    return Bound(min(r["lower"] for r in summary.values()), summary, float(coverage))


class Limit(nn.Module):
    """Restrict a proposed increase to an already approved scalar movement.

    Feed tensors on [0,1]. Use a shared direction. A proposal below the
    existing movement cannot revoke it here. Pass any identity veto first.
    """

    def __init__(self, lower):
        super().__init__()
        require(type(lower) in (int, float) and math.isfinite(lower), "invalid lower bound")
        # Round the empirical bound strictly inward, then reserve one
        # extra ULP for subtraction over unit-scale stored strengths.
        v = torch.tensor(max(0.0, min(lower, 1.0)), dtype=torch.float32)
        self.register_buffer("twice", (2.0 * v - 4.0 * torch.finfo(v.dtype).eps).clamp_min(0.0))
        self.eval()

    def forward(self, existing, proposed):
        require(
            isinstance(existing, torch.Tensor)
            and isinstance(proposed, torch.Tensor)
            and existing.shape == proposed.shape
            and existing.numel()
            and existing.dtype == proposed.dtype == self.twice.dtype == torch.float32
            and existing.device == proposed.device == self.twice.device,
            "unaligned movement strengths",
        )
        x = existing.clamp(0.0, 1.0)
        return torch.maximum(x, torch.minimum(proposed.clamp(0.0, 1.0), self.twice - x))
