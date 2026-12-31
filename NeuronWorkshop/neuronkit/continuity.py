"""Identity consistency for a proposed latent movement.

Train on paired sequences where the middle subject either stays the
same or is replaced. Hold backdrop, scale and movement fixed within
each pair. A validation split with new subjects and textures is
essential. Agreement with a physically plausible motion does not imply
object identity. Neither criterion certifies open-world tracking.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .motion_check import Consistent
from .anticipate import _level
from .stateflow import _tensor
from .systems import finite
from .object_store import require


def _stats(a, b, raw_a, raw_b):
    # Symmetric regional statistics after registration. Pooling weights
    # come from both sides, treating equal evidence equally everywhere.
    floor = 1.0e-12
    s1 = a.square().sum(2)
    s2 = b.square().sum(2)
    energy = s1 + s2
    error = (a - b).square().sum(2)
    raw_error = (raw_a - raw_b).square().sum(2)
    median = energy.median(1, keepdim=True).values
    fresh = (energy - 1.5 * median).clamp_min(0.0)
    weight = fresh / fresh.amax(1, keepdim=True).clamp_min(floor)
    norm = energy.clamp_min(floor)
    variables = [error, raw_error, (s1.sqrt() - s2.sqrt()).square()]
    # Compare relative size, aligned texture and registration error
    # against expected noise at several foreground concentrations.
    rows = []
    for w in (torch.ones_like(weight), weight, weight.square(), weight.pow(4)):
        area = w.sum(1).clamp_min(floor)
        total = (w * norm).sum(1).clamp_min(floor)
        rows.append(torch.log1p((w * energy).sum(1) / (area * median[:, 0].clamp_min(floor))))
        for v in variables:
            avg = (w * v).sum(1)
            rows.append(torch.log1p(100.0 * avg / total))
            rows.append(torch.log1p(avg / (area * v.median(1).values.clamp_min(floor))))
        r = (error / norm).clamp_max(2.0)
        rows.append((w * r).sum(1) / area)
    return torch.stack(rows, 1)


class Portrayal(nn.Module):
    """A three-scale 96-dimensional symmetric motion descriptor.

    Attach after the motion proposal. All three scales compare the
    original trajectories in measured feature spaces. No absolute
    coordinates or motion-index embeddings are stored.
    """

    width = 96

    def __init__(self, metrics):
        super().__init__()
        require(
            _tensor(metrics, 3) and len(metrics) == 2 and metrics.size(1) == metrics.size(2),
            "invalid appearance metrics",
        )
        self.register_buffer("metrics", metrics.detach().float().clone().contiguous())
        require(finite(self.metrics), "appearance metric overflow")
        self.eval()

    def forward(self, past, current, slot, *, motion, max_bytes=256 * 1024**2):
        require(
            isinstance(motion, Consistent)
            and isinstance(past, torch.Tensor)
            and past.ndim == 3
            and past.device == self.metrics.device
            and past.size(2) == self.metrics.size(1)
            and isinstance(slot, torch.Tensor)
            and slot.dtype == torch.long
            and slot.shape == (len(past),)
            and slot.device == past.device
            and self.metrics.dtype == torch.float32,
            "invalid appearance inputs",
        )
        motion._check(past, current, max_bytes)
        require(
            bool(((slot >= 0) & (slot < len(motion.bank.left))).all()),
            "action index outside motion bank",
        )
        with torch.autocast(past.device.type, enabled=False):
            l = motion.bank.left.index_select(0, slot)
            r = motion.bank.right.index_select(0, slot)
            raw = l @ past @ r
            p, q = motion.contrast(torch.cat([past, current], 0)).chunk(2)
            z = l @ p @ r
            columns = [_stats(z, q, raw, current)]
            for factor in self.metrics:
                columns.append(_stats(z @ factor, q @ factor, raw @ factor, current @ factor))
            return torch.cat(columns, 1)


@torch.no_grad()
def calibrate(states, differences, *, shrink=0.025, max_bytes=512 * 1024**2):
    """Build two whitening transforms from position-by-channel samples.

    Use actual visual features and the deviation after aligning *same*
    subjects only. Supply detached CPU observations. This estimates a
    second moment around zero. It does not remove a learned intercept.
    """
    require(
        _tensor(states, 3)
        and _tensor(differences, 3)
        and states.shape[-1] == differences.shape[-1]
        and states.device.type == differences.device.type == "cpu"
        and type(shrink) in (int, float)
        and 0 < shrink <= 1.0
        and type(max_bytes) is int
        and max_bytes
        >= 8 * (3 * max(states.numel(), differences.numel()) + 18 * states.size(2) ** 2),
        "invalid visual calibration or resource budget",
    )
    outputs = []
    for m in (states, differences):
        x = m.double().flatten(0, 1)
        gram = x.T @ x
        require(finite(gram) and gram.diagonal().sum() > 0, "degenerate channel calibration")
        lam, q = torch.linalg.eigh(gram)
        span = lam.mean()
        coeff = (lam.clamp_min(0.0) / span + shrink).rsqrt()
        outputs.append((q * coeff) @ q.T)
    return Portrayal(torch.stack(outputs))


class Fidelity(nn.Module):
    """Read-only two-layer verifier with configurable empirical gate."""

    def __init__(self, representation, center, scale, hidden, bias, read, offset, band):
        super().__init__()
        require(
            isinstance(representation, Portrayal)
            and _tensor(center, 1)
            and _tensor(scale, 1)
            and center.shape == scale.shape == (representation.width,)
            and _tensor(hidden, 2)
            and hidden.size(1) == len(center)
            and _tensor(bias, 1)
            and _tensor(read, 1)
            and len(hidden) == len(bias) == len(read)
            and _tensor(offset, 1)
            and len(offset) == 1
            and _tensor(band, 1)
            and len(band) == 2,
            "wrong appearance reader geometry",
        )
        self.representation = representation
        for a, v in [
            ("center", center),
            ("scale", scale),
            ("hidden", hidden),
            ("bias", bias),
            ("read", read),
            ("offset", offset),
            ("band", band),
        ]:
            self.register_buffer(a, v.detach().float().contiguous().clone())
        require(
            all(v.device == center.device and finite(v) for v in self.buffers())
            and (self.scale > 0.0).all()
            and self.band[0] < self.band[1],
            "unstable appearance parameters",
        )
        self.evidence = nn.Identity()
        self.eval()

    def score(self, features):
        require(
            isinstance(features, torch.Tensor)
            and features.ndim == 2
            and len(features) > 0
            and features.shape[1:] == self.center.shape
            and features.device == self.center.device
            and features.dtype == self.center.dtype == torch.float32,
            "invalid appearance table",
        )
        with torch.autocast(features.device.type, enabled=False):
            x = ((features - self.center) / self.scale).clamp(-6.0, 6.0)
            z = F.silu(F.linear(x, self.hidden, self.bias))
            return self.evidence(F.linear(z, self.read[None], self.offset))

    def forward(self, past, current, slot, *, motion, max_bytes=256 * 1024**2):
        x = self.representation(past, current, slot, motion=motion, max_bytes=max_bytes)
        return _level(self.score(x), self.band)


@dataclass(frozen=True)
class Learned:
    reader: Fidelity
    losses: tuple


def learn(
    representation,
    features,
    positive,
    *,
    hidden=24,
    steps=300,
    batch=256,
    seed=183,
    step=0.008,
    penalty=0.003,
    band=(-0.5, 1.0),
    max_bytes=512 * 1024**2,
):
    """Fit a balanced verifier. Train and choose limits on distinct data.

    Uses an isolated CPU random generator. Set thread counts before starting
    for deterministic experiments. Inference uses stored tensors only.
    """
    require(
        isinstance(representation, Portrayal)
        and _tensor(features, 2)
        and features.device.type == representation.metrics.device.type == "cpu"
        and features.size(1) == representation.width
        and isinstance(positive, torch.Tensor)
        and positive.device == features.device
        and positive.dtype == torch.bool
        and positive.shape == (len(features),)
        and positive.any()
        and (~positive).any()
        and all(type(v) is int and 1 <= v <= 1_000_000 for v in (hidden, steps, batch))
        and type(seed) is int
        and 0 <= seed < 2**63
        and all(
            type(v) in (float, int) and math.isfinite(v) and 0 < v <= 1.0 for v in (penalty, step)
        )
        and type(band) in (tuple, list)
        and len(band) == 2
        and all(type(a) in (float, int) and math.isfinite(a) for a in band)
        and band[0] < band[1]
        and type(max_bytes) is int
        and max_bytes
        >= 4
        * (
            6 * features.numel()
            + 20 * hidden * (features.size(1) + 1)
            + 14 * batch * (hidden + features.size(1))
            + steps * 2
        ),
        "unusable appearance data or budget",
    )
    x = features.detach().float()
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.015)
    x = ((x - center) / scale).clamp(-6.0, 6.0)
    index = torch.arange(len(x))
    good = index[positive]
    bad = index[~positive]
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(hidden, x.size(1), generator=gen) / math.sqrt(x.size(1))
    h = torch.zeros(hidden)
    v = torch.randn(hidden, generator=gen) / math.sqrt(hidden)
    c = torch.zeros(1)
    params = [p.requires_grad_() for p in (w, h, v, c)]
    loss = []
    with torch.enable_grad():
        opt = torch.optim.AdamW(params, lr=step, weight_decay=penalty)
        for i in range(steps):
            count = batch // 2 + int(batch % 2 and i % 2)
            ids = torch.cat(
                [
                    rows[torch.randint(len(rows), (n,), generator=gen)]
                    for rows, n in ((good, count), (bad, batch - count))
                ]
            )
            out = F.silu(F.linear(x[ids], w, h)) @ v + c
            score = F.binary_cross_entropy_with_logits(out, positive[ids].float())
            opt.zero_grad(set_to_none=True)
            score.backward()
            torch.nn.utils.clip_grad_norm_(params, 4.0)
            opt.step()
            if i % 10 == 0 or i == steps - 1:
                loss.append(float(score.detach()))
    return Learned(
        Fidelity(representation, center, scale, w, h, v, c, torch.tensor(band)), tuple(loss)
    )


class Tracked(Consistent):
    """Require both motion and learned continuity for any prediction."""

    def __init__(self, bank, reader, **opts):
        require(isinstance(reader, Fidelity) and not reader.training, "invalid identity reader")
        super().__init__(bank, **opts)
        require(
            reader.center.device == bank.left.device
            and reader.representation.metrics.size(1) == self.shape[1],
            "unmatched appearance model",
        )
        self.reader = reader
        self.identified = nn.Identity()
        self.eval()

    def decide(self, past, current, *, max_bytes=256 * 1024**2):
        rate = super().decide(past, current, max_bytes=max_bytes)
        agree = self.reader(past, current, rate.argmax(1), motion=self, max_bytes=max_bytes)
        return self.identified(rate * agree)
