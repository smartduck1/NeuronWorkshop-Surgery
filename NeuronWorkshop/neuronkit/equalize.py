"""Match a SiLU receptor's drive to the measured energy of the native MLP.

The ideal drive for fixed relative movement at unit column length is
||z|| sqrt(power+inner). Fit a single tied row by inverting x*SiLU(x)
on the positive branch. Both gates use the same stored weights. The
result is a nonnegative product even if an unfamiliar projection turns
negative. No signal is delivered without the separate control input.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .object_store import require
from .systems import RidgeMap, finite


def _pos(z):
    return type(z) in (int, float) and math.isfinite(z) and z > 0


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.is_floating_point() and x.ndim == 2 and finite(x)


@torch.no_grad()
def invert(goal, *, iterations=10):
    """Positive solution of t squared times sigmoid(t) equal to goal."""
    require(
        isinstance(goal, torch.Tensor)
        and goal.is_floating_point()
        and finite(goal)
        and goal.min() >= 0
        and type(iterations) is int
        and 1 <= iterations <= 80,
        "invalid drive",
    )
    v = goal.double()
    # The fixed point lies in [sqrt(v),sqrt(2v)].
    x = v.sqrt()
    for _ in range(iterations):
        x = v.sqrt() * torch.rsqrt(x.sigmoid())
    require(finite(x), "drive inverse overflow")
    return x


def energy(z, power, *, inner=1.0e-6):
    require(
        _matrix(z)
        and isinstance(power, torch.Tensor)
        and power.shape == (len(z),)
        and power.is_floating_point()
        and power.device == z.device
        and finite(power)
        and power.min() >= 0
        and _pos(inner),
        "bad path energies",
    )
    amp = z.detach().double().norm(dim=1) * (power.detach().double() + inner).sqrt()
    require(finite(amp) and amp.min() > 0, "no reference energy")
    return amp


@dataclass(frozen=True)
class Tied:
    row: torch.Tensor
    gain: float
    report: dict

    @torch.no_grad()
    def measure(self, x, *, chunk=1024, round_to=None):
        """Replay a single effective row, optionally simulating stored intermediate dtype."""
        require(
            _matrix(x)
            and x.device == self.row.device
            and x.size(1) == self.row.numel()
            and type(chunk) is int
            and chunk > 0
            and round_to in (None, torch.float16, torch.float32, torch.bfloat16, torch.float64),
            "bad replay states",
        )
        dtype = round_to or torch.float64
        r = self.row.double()
        z = torch.cat([part.double() @ r for part in x.split(chunk)])
        pulse = z.to(dtype) * self.gain
        y = (F.silu(pulse) * pulse).double()
        require(finite(y), "stored drive overflow")
        return y


@torch.inference_mode(False)
@torch.no_grad()
def learn(
    x,
    goal,
    *,
    gain=1.0,
    ridge=0.1,
    dtype=torch.float32,
    precision=torch.float64,
    strength=1.0,
    round_to=None,
    max_bytes=1024**3,
):
    """Estimate gate=up=row for a train-only panel. No weight mutation.

    strength scales the desired positive activation. For actual inference
    use the model's stored common gain. This measurement cannot account
    for a different backend's matrix multiply, kernels or input states.
    """
    require(
        _matrix(x)
        and isinstance(goal, torch.Tensor)
        and goal.is_floating_point()
        and goal.device == x.device
        and goal.shape == (len(x),)
        and finite(goal)
        and goal.min() > 0
        and _pos(gain)
        and _pos(strength)
        and _pos(ridge)
        and dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        and precision in (torch.float32, torch.float64),
        "bad receptor or training values",
    )
    require(
        type(max_bytes) is int
        and max_bytes >= 8 * (3 * x.numel() + 3 * min(x.shape) ** 2 + 40 * sum(x.shape)),
        "fit over budget",
    )
    target = goal.detach().double() * strength
    response = invert(target)
    model = RidgeMap(x, ridge, precision=precision, max_bytes=max_bytes)
    w = (model.fit(response).double() / gain).to(dtype).contiguous()
    require(finite(w), "gate storage overflow")
    value = Tied(w, gain, {}).measure(x, round_to=round_to)
    relative = value / target
    require(finite(relative), "relative drive overflow")
    stats = relative.quantile(relative.new_tensor([0.0, 0.01, 0.5, 0.99, 1.0])).tolist()
    return Tied(
        w,
        gain,
        dict(
            ridge=ridge,
            conditions=len(x),
            strength=strength,
            inactive=int((value == 0).sum()),
            relative=stats,
            rms_fraction=float((relative - 1.0).square().mean().sqrt()),
            norm=float(w.double().norm()),
        ),
    )
