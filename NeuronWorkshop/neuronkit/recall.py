"""Learn how a shared hidden state drives intermittently active neurons.

A receiver may expose only one or two active features at any time.
Treating silent features as negative examples can reverse the fitted
connection. Decode the contributing direction in the receiver's own
basis and solve each channel on its observed support. No output labels
or readout changes are used. The fit is observational, so always test
fresh prompts, causal ablations and scrambled mappings on the host.
"""

from dataclasses import dataclass
import math
import torch
from torch import nn

from .history_wire import _register, _step
from .object_store import require
from .stateflow import _tensor
from .systems import finite


def _rate(x):
    return type(x) in (float, int) and math.isfinite(x)


@torch.no_grad()
def invert(writes, down, *, max_condition=100.0, max_relative=0.01, max_bytes=512 * 1024**2):
    """Estimate channel activity in a single additive write, after normalization.

    Only use an actual isolated projection output. The residual check can
    catch mixing with the host. Overlapping components in the same span
    are unidentifiable and require an intervention instead.
    """
    require(
        _tensor(writes, 2)
        and _tensor(down, 2)
        and writes.size(1) == down.size(0)
        and down.size(0) >= down.size(1)
        and down.device == writes.device
        and _rate(max_condition)
        and max_condition >= 1.0
        and _rate(max_relative)
        and 0 <= max_relative < 1
        and type(max_bytes) is int,
        "bad down projection",
    )
    n, d = writes.shape
    k = down.size(1)
    require(
        max_bytes >= 8 * (d * k * 6 + n * d * 3 + n * k * 4 + k * k * 4), "inverse exceeds budget"
    )
    a = down.double()
    u, s, v = torch.linalg.svd(a, full_matrices=False)
    require(
        s[-1].item() > 0 and s[0] <= s[-1] * max_condition, "receiver basis is not identifiable"
    )
    x = writes.double()
    raw = ((x @ u) / s) @ v
    residual = (raw @ a.T - x).norm(dim=-1) / x.norm(dim=-1).clamp_min(1.0e-20)
    require(
        finite(raw) and finite(residual) and residual.max() <= max_relative,
        "receiver output not in expected span",
    )
    return raw, dict(condition=float(s[0] / s[-1]), relative=float(residual.max()))


@dataclass(frozen=True)
class Association:
    directions: torch.Tensor
    magnitude: torch.Tensor
    supported: torch.Tensor
    report: dict


@torch.no_grad()
def associate(
    states,
    responses,
    *,
    units=None,
    minimum=8,
    absolute=1.0e-5,
    relative=0.5,
    quantile=0.5,
    ridge=0.001,
    max_condition=1000.0,
    max_bytes=512 * 1024**2,
):
    """Fit signs from signed responses and optional positive drive scales.

    Supply one state and a vector of signed isolated downstream responses
    per observation. units may contain matching *pre-gate* activity to
    calibrate magnitude. The caller must check the active gate has the
    expected polarity. Peak and relative thresholds define support.
    """
    require(
        _tensor(states, 2)
        and _tensor(responses, 2)
        and len(states) == len(responses)
        and states.device == responses.device
        and type(minimum) is int
        and minimum > 0
        and all(_rate(t) for t in (absolute, relative, quantile, ridge, max_condition))
        and absolute > 0
        and 0 <= relative <= 1
        and 0 <= quantile <= 1
        and ridge >= 0
        and max_condition >= 1
        and type(max_bytes) is int,
        "invalid paired activities",
    )
    require(
        units is None
        or (
            _tensor(units, 2)
            and units.shape == responses.shape
            and units.device == responses.device
        ),
        "unaligned scales",
    )
    n, d = states.shape
    k = responses.size(1)
    require(
        max_bytes >= 8 * (6 * n * d + 8 * n * k + 8 * d * d + 2 * d * k + 4 * n),
        "association exceeds budget",
    )
    x = states.double()
    y = responses.double()
    a = y.abs()
    power = units.double().abs() if units is not None else a
    keep = (a >= absolute) & (a >= a.amax(1, keepdim=True) * relative)
    count = keep.sum(0)
    require(count.min() >= max(minimum, d), "under-observed channel")
    fitted = []
    scale = []
    quality = []
    for j in range(k):
        z = x[keep[:, j]]
        goal = y[keep[:, j], j].sign()
        require(goal.min() < 0 and goal.max() > 0, "missing polarity")
        u, s, v = torch.linalg.svd(z, full_matrices=False)
        require(s[-1] > 0 and s[0] <= s[-1] * max_condition, "state unidentifiable on channel")
        c = v.T @ ((s / (s.square() + ridge)) * (u.T @ goal))
        delta = z @ c * goal
        magnitude = power[keep[:, j], j].quantile(quantile)
        require(magnitude > 0 and finite(c) and finite(delta), "missing or unbounded drive")
        quality.append(
            dict(
                positive=int((goal > 0).sum()),
                used=len(goal),
                wrong=int((delta <= 0).sum()),
                weakest=float(delta.min()),
                condition=float(s[0] / s[-1]),
                scale=float(magnitude),
            )
        )
        fitted.append(c)
        scale.append(magnitude)
    weight = torch.stack(fitted, 1).float()
    strength = torch.stack(scale).float()
    require(finite(weight) and finite(strength) and strength.min() > 0, "unrepresentable fit")
    return Association(
        weight,
        strength,
        keep,
        dict(
            observations=n,
            details=quality,
            quantile=quantile,
            support=float(keep.double().mean()),
            has_raw=units is not None,
        ),
    )


class Recall(nn.Module):
    """A learned projection from a shared state into a bank of input neurons.

    limits is [inactive_norm, trusted_norm, sharpness, blend, gain].
    Usually connect to the up projection in a gated MLP. Its own gate
    then still determines where any response contributes. Multiple
    incompatible gates can leak updates. Check quiet controls separately.
    """

    def __init__(self, directions, magnitude, limits):
        super().__init__()
        require(
            _tensor(magnitude, 1)
            and _tensor(directions, 2)
            and len(magnitude) == directions.size(1)
            and magnitude.min() > 0,
            "bad drive scale",
        )
        _register(self, directions=directions, scale=magnitude[None, :], limits=limits)
        p = self.limits.tolist()
        require(
            len(p) == 5
            and 0 <= p[0] < p[1]
            and p[2] > 0
            and 0 <= p[3] <= 1
            and p[4] >= 0
            and self.scale.min() > 0
            and finite(self.scale * self.limits[-1]),
            "bad recall configuration",
        )
        self.proposal = nn.Identity()
        self.eval()

    def forward(self, neurons, states):
        require(
            isinstance(neurons, torch.Tensor)
            and isinstance(states, torch.Tensor)
            and neurons.ndim == states.ndim == 3
            and neurons.shape[:2] == states.shape[:2]
            and (states.size(-1), neurons.size(-1)) == self.directions.shape
            and neurons.is_floating_point()
            and neurons.device == states.device == self.scale.device
            and self.directions.dtype == states.dtype == torch.float32,
            "bad hidden inputs",
        )
        with torch.autocast(neurons.device.type, enabled=False):
            sure = _step(states.norm(dim=-1, keepdim=True), self.limits[:2]) * self.limits[3]
            drive = ((states @ self.directions) * self.limits[2]).clamp(-1.0, 1.0) * self.scale
            proposal = self.proposal(drive * self.limits[-1])
            mixed = torch.lerp(neurons.float(), proposal, sure)
            return torch.where(sure == 0.0, neurons, mixed.to(neurons.dtype))
