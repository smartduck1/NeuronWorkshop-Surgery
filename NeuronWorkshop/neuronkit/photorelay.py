"""Learn a neural response to the distribution of contrast in a latent frame.

Use for single-subject scenes with a quiet background. The learner gets
paired visual states and native activations. It assumes no grid topology,
location labels or output vocabulary. This is a fallible attention prior.
Measure on clutter, weak subjects and unsupported frames as well.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .stateflow import _tensor
from .object_store import require
from .systems import finite


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _features(states, power, threshold):
    baseline = states.median(dim=-2, keepdim=True).values
    energy = (states - baseline).square().sum(-1)
    floor = energy.median(dim=-1, keepdim=True).values
    raw = (energy - threshold * floor).clamp_min(0.0)
    peak = raw.amax(-1, keepdim=True)
    relative = raw / peak.clamp_min(1.0e-20)
    if power == 1.0:
        spread = relative
    elif power == 2.0:
        spread = relative.square()
    else:
        spread = torch.where(relative > 0, relative.clamp_min(1.0e-16).pow(power), 0.0)
    return spread / spread.sum(-1, keepdim=True).clamp_min(1.0e-16), peak


class Contrast(nn.Module):
    """Read visual contrast as an interpolated sender activity.

    A uniform scene returns zero. Observe the uncalibrated response and
    strength when setting a gate. No evidence is passed below the lower
    contrast bound. A high response is not evidence of a unique subject.
    """

    def __init__(self, projection, *, power=1.0, threshold=2.0, band=(0.0, 1.0e-6)):
        super().__init__()
        require(
            _tensor(projection, 2)
            and len(projection) >= 3
            and _number(power)
            and 0.25 <= power <= 4
            and _number(threshold)
            and 0 <= threshold <= 1.0e3
            and isinstance(band, (tuple, list))
            and len(band) == 2
            and all(map(_number, band))
            and 0 <= band[0] < band[1],
            "invalid contrast parameters",
        )
        v = projection.detach().float().contiguous().clone()
        bounds = v.new_tensor(band)
        require(finite(v) and finite(bounds) and bounds[0] < bounds[1], "invalid stored parameters")
        self.register_buffer("projection", v)
        self.register_buffer("band", bounds)
        self.power = float(power)
        self.threshold = float(threshold)
        self.attention = nn.Identity()
        self.signal = nn.Identity()
        self.eval()

    def forward(self, states):
        require(
            isinstance(states, torch.Tensor)
            and states.is_floating_point()
            and states.ndim >= 3
            and states.numel()
            and states.size(-2) == len(self.projection)
            and states.device == self.projection.device
            and self.projection.dtype == torch.float32,
            "incorrect visual field",
        )
        with torch.autocast(states.device.type, enabled=False):
            feature, peak = _features(states.float(), self.power, self.threshold)
            g = ((peak - self.band[0]) / (self.band[1] - self.band[0])).clamp(0.0, 1.0)
            return self.signal((self.attention(feature) @ self.projection) * g)


@dataclass(frozen=True)
class Alignment:
    module: Contrast
    report: dict


@torch.no_grad()
def align(
    states,
    activity,
    *,
    power=1.0,
    threshold=2.0,
    ridge=0.002,
    band=(0.0, 1.0e-6),
    max_bytes=512 * 1024**2,
):
    """Fit a regularized cross-modal map on common stimuli.

    The two spaces need not have equal dimension. Targets can be paired
    pre-activation vectors from a different stimulus. Show the same object
    at many locations and hold out entire objects, layouts and backgrounds.
    """
    require(
        _tensor(states, 3)
        and _tensor(activity, 2)
        and len(states) == len(activity) >= 2
        and states.device == activity.device
        and _number(ridge)
        and 0 < ridge <= 1
        and type(max_bytes) is int,
        "invalid alignment observations",
    )
    n, p, q = states.shape
    d = activity.size(1)
    estimate = 8 * (n * p * (q * 5 + 12) + 6 * (p * p + p * d + n * d))
    require(max_bytes >= estimate, "contrast fit exceeds budget")
    settings = dict(power=power, threshold=threshold, band=band)
    Contrast(states.new_zeros(p, d), **settings)
    data, peak = _features(states.double(), power, threshold)
    tap = ((peak - band[0]) / (band[1] - band[0])).clamp(0.0, 1.0)
    data *= tap
    gram = data.T @ data
    reg = gram.diagonal().mean() * ridge
    require(
        finite(gram) and reg > 0 and activity.double().norm() > 0,
        "no stimulus variation or response",
    )
    gram.diagonal().add_(reg)
    x = torch.linalg.solve(gram, data.T @ activity.double())
    sensor = Contrast(x, **settings)
    value = sensor(states).double()
    error = (value - activity.double()).norm() / activity.double().norm()
    singular = torch.linalg.svdvals(data)
    require(
        finite(error) and singular.numel() > 1 and singular[1] > singular[0] * 1.0e-8,
        "singular alignment",
    )
    return Alignment(
        sensor,
        dict(
            shape=[n, p, q, d],
            relative=float(error),
            silent=int((tap == 0).sum()),
            peak=[float(peak.min()), float(peak.median()), float(peak.max())],
            regularization=float(reg),
            rank=int((singular > singular[0] * 1.0e-8).sum()),
            estimate=estimate,
            **settings,
        ),
    )
