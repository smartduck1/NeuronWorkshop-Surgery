"""A compact camera made from an existing patch projection.

Fit the projection only on static scenes. A separate decoder estimates
what information can be recovered after intervening on a hidden state.
The sensor is a convolution, immediately followed by a linear combination
of donor channels. It can be compiled into a single convolution. No
external image model or image classifier is required during a forward.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .stateflow import _tensor
from .systems import finite
from .object_store import require


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


class Lens(nn.Module):
    """Batched nonoverlapping patches [B,C,H,W] to [B,locations,features].

    Calibrate and supply frames with the same scale and channel order.
    No clamping, resizing, normalization by inferred label or positional
    parameters. restore() reads the linear observation of a latent frame.
    """

    def __init__(self, kernel, center, decoder):
        super().__init__()
        require(
            _tensor(kernel, 4)
            and kernel.size(2) == kernel.size(3)
            and _tensor(center, 1)
            and center.shape == (kernel.size(1),)
            and _tensor(decoder, 2)
            and decoder.shape == (kernel.size(0), kernel[0].numel())
            and center.device == decoder.device == kernel.device,
            "misaligned camera components",
        )
        for k, t in [("kernel", kernel), ("center", center), ("decoder", decoder)]:
            v = t.float().detach().contiguous().clone()
            require(finite(v), "camera overflow")
            self.register_buffer(k, v)
        self.eval()

    def forward(self, frames):
        p = self.kernel.size(2)
        require(
            isinstance(frames, torch.Tensor)
            and frames.ndim == 4
            and min(frames.shape) > 0
            and frames.size(1) == len(self.center)
            and frames.size(2) % p == frames.size(3) % p == 0
            and frames.device == self.kernel.device
            and frames.is_floating_point()
            and self.kernel.dtype == torch.float32,
            "bad image plane",
        )
        with torch.autocast(frames.device.type, enabled=False):
            x = frames.float() - self.center[:, None, None]
            return F.conv2d(x, self.kernel, stride=p).flatten(2).transpose(1, 2).contiguous()

    def restore(self, encoded, height):
        require(
            isinstance(encoded, torch.Tensor)
            and encoded.ndim == 3
            and min(encoded.shape) > 0
            and encoded.size(-1) == len(self.kernel)
            and type(height) is int
            and height >= 1
            and encoded.size(1) % height == 0
            and encoded.device == self.decoder.device
            and self.decoder.dtype == encoded.dtype == torch.float32,
            "invalid latent frame",
        )
        width = encoded.size(1) // height
        p = self.kernel.size(-1)
        with torch.autocast(self.kernel.device.type, enabled=False):
            data = encoded @ self.decoder
            pixels = data.view(len(encoded), height, width, -1, p, p)
            image = pixels.permute(0, 3, 1, 4, 2, 5).reshape(
                len(encoded), -1, height * p, width * p
            )
            return image + self.center[:, None, None]


@dataclass(frozen=True)
class OpticalFit:
    lens: Lens
    mixing: torch.Tensor
    report: dict


def _principal(v, features):
    values, vectors = torch.linalg.eigh((v + v.T) * 0.5)
    w = values[-features:].flip(0)
    require(w[-1] > w[0] * 1.0e-12 and w[-1] > 0, "insufficient independent features")
    return w, vectors[:, -features:].flip(1)


@torch.no_grad()
def learn(
    frames,
    donor,
    features,
    *,
    equalize=0.6,
    ridge=1.0e-6,
    goal="feature",
    damping=0.001,
    batch=48,
    max_bytes=1024**3,
):
    """Compress donor responses using observed patch covariance.

    feature preserves donor activation energy. image fits observed pixel
    variance through the donor channels using a truncated regularized
    least squares prediction. Compare on held-out frames. The inverse
    readout is a training regression, not a reversible neural network.
    """
    require(
        _tensor(frames, 4)
        and _tensor(donor, 4)
        and donor.device == frames.device
        and donor.size(2) == donor.size(3)
        and frames.size(1) == donor.size(1)
        and type(features) is int
        and 1 <= features <= min(len(donor), donor[0].numel())
        and all(_number(v) for v in (equalize, ridge, damping))
        and 0 <= equalize <= 1
        and 0 < ridge < 1
        and 0 < damping < 1
        and type(batch) is int
        and batch > 0
        and goal in ("feature", "image")
        and type(max_bytes) is int,
        "invalid lens fit",
    )
    k = len(donor)
    p = donor.size(2)
    d = donor[0].numel()
    n, c, h, w = frames.shape
    need = 8 * (4 * min(n, batch) * c * h * w + 9 * d * d + 9 * k * k + 9 * k * d)
    require(h % p == w % p == 0 and max_bytes >= need, "incomplete patches or excessive budget")
    samples = n * (h // p) * (w // p)
    center = frames.mean((0, 2, 3), dtype=torch.float64)
    moment = center.new_zeros(d, d)
    for v in frames.split(batch):
        x = v.double() - center[:, None, None]
        patch = F.unfold(x, kernel_size=p, stride=p).transpose(1, 2).reshape(-1, d)
        moment.addmm_(patch.T, patch)
    moment /= samples
    weight = donor.double().flatten(1)
    covariance = weight @ moment @ weight.T
    require(finite(covariance), "patch covariance overflow")
    if goal == "feature":
        variance, direction = _principal(covariance, features)
        transform = direction.T
    else:
        # Predict through the actual donor bottleneck. This does not
        # assume that the patch kernel has an exact left inverse.
        reg = covariance.clone()
        reg.diagonal().add_(damping * covariance.diagonal().mean())
        coefficient = torch.linalg.solve(reg, weight @ moment)
        explained = (moment @ weight.T) @ coefficient
        _, modes = _principal(explained, features)
        base = (coefficient @ modes).T
        variance, direction = _principal(base @ covariance @ base.T, features)
        transform = direction.T @ base
    transform *= variance[:, None].pow(-equalize * 0.5)
    compressed = transform @ weight
    fields = compressed @ moment @ compressed.T
    regular = fields.clone()
    regular.diagonal().add_(ridge * fields.diagonal().mean())
    decoder = torch.linalg.solve(regular, compressed @ moment)
    cam = Lens(compressed.reshape(features, c, p, p), center, decoder)
    err = compressed.T @ decoder - torch.eye(d, dtype=moment.dtype, device=moment.device)
    ratio = ((err.T @ moment @ err).trace() / moment.trace()).clamp_min(0.0)
    require(
        finite(transform) and finite(ratio) and finite(transform.float()), "unstable convolution"
    )
    return OpticalFit(
        cam,
        transform,
        dict(
            observations=n,
            patches=samples,
            features=features,
            channels=k,
            goal=goal,
            spectrum=[float(variance[-1]), float(variance[0])],
            relative_rms=float(ratio.sqrt()),
            equalize=equalize,
            ridge=ridge,
            damping=damping,
            estimated_bytes=need,
        ),
    )
