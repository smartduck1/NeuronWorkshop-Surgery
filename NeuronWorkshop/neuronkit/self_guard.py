"""Selective repair of an active neural subspace.

A trained route can damage an already useful representation when it
normalizes every successful example to the same amplitude. Compare
orientation and relative strength inside the affected subspace instead.
The untouched branch is exact when both signals already agree. Compatible
does not mean correct. A confidently wrong memory can still cause harm.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

from .history_wire import Receptor, _step
from .object_store import require
from .stateflow import _tensor
from .systems import finite


def alignment(original, proposed):
    """Corresponding rows must already be in the same subspace and units."""
    strength = original.norm(dim=-1, keepdim=True)
    goal = proposed.norm(dim=-1, keepdim=True)
    similarity = F.cosine_similarity(original, proposed, dim=-1, eps=1.0e-12)[..., None]
    return similarity, strength / goal.clamp_min(1.0e-12)


@torch.no_grad()
def fit(original, proposed, *, lower=0.02, margin=0.02, span=0.2, attenuation=0.75):
    """Derive two agreement bands from previously compatible states.

    Supply the projected components alone. Rows with an absent proposal
    do not identify an angular criterion and must be handled separately.
    Retain every observation when reporting calibration performance.
    """
    require(
        _tensor(original, 2)
        and _tensor(proposed, 2)
        and len(original) >= 4
        and original.shape == proposed.shape
        and original.device == proposed.device
        and all(
            type(t) in (int, float) and math.isfinite(t) for t in (lower, margin, span, attenuation)
        )
        and 0 <= lower < 0.5
        and 0 < margin < 1
        and 0 < span <= 1
        and 0 < attenuation <= 1,
        "bad alignment calibration",
    )
    x, y = original.double(), proposed.double()
    require(y.norm(dim=1).min() > 1.0e-12, "need nonzero proposals")
    a, b = alignment(x, y)
    angle = float(a.quantile(lower)) - margin
    level = float(b.quantile(lower)) * attenuation
    require(finite(a) and finite(b) and angle > 0 and level > 0, "inconsistent reference states")
    settings = x.new_tensor([angle - span, angle, level * 0.5, level]).float()
    require(
        finite(settings)
        and -1 <= settings[0] < settings[1] <= 1.0
        and 0 < settings[2] < settings[3],
        "unrepresentable agreement band",
    )
    return settings, dict(
        rows=len(x),
        lower=lower,
        limits=settings.tolist(),
        compatible=int(((a >= settings[1]) & (b >= settings[3])).sum()),
        weakest=float(a.min()),
        smallest=float(b.min()),
    )


class Selective(nn.Module):
    """Apply a Receptor only where its proposed feature disagrees.

    Use on existing neuron activations at the original projection's input.
    A zero receptor activation is normally preserved by the receptor itself.
    Specify (low,high) for cosine and relative energy. Values above *both*
    upper endpoints preserve the original response bit for bit.
    """

    def __init__(self, receptor, bands):
        super().__init__()
        require(
            isinstance(receptor, Receptor)
            and not receptor.training
            and _tensor(bands, 1)
            and bands.shape == (4,)
            and bands.device == receptor.projection.device,
            "need a compatible receptor and bands",
        )
        self.register_buffer("bands", bands.float().detach().clone())
        a, b, c, d = self.bands.tolist()
        require(-1 <= a < b <= 1 and 0 <= c < d and math.isfinite(d), "wrong agreement range")
        self.receptor = receptor
        self.repair = nn.Identity()
        self.eval()

    def forward(self, neurons, states):
        proposal = self.receptor(neurons, states)
        r = self.receptor
        with torch.autocast(r.projection.device.type, enabled=False):
            original = neurons.float() @ r.projection
            target = states @ r.write
            direction, ratio = alignment(original, target)
            trust = _step(direction, self.bands[:2]) * _step(ratio, self.bands[2:])
            correction = self.repair(1.0 - trust)
            change = torch.lerp(neurons.float(), proposal.float(), correction)
            return torch.where(
                (correction == 0.0) | (neurons == proposal), neurons, change.to(neurons.dtype)
            )


class Concordant(nn.Module):
    """Per-neuron signed preservation for an existing two-input receiver.

    Use only where sign and per-unit strength identify compatibility.
    A wide mixing projection needs Selective instead. The receiver should
    preserve latent silence itself. A compatible sign with large amplitude
    is preserved even if a proposed replacement would be smaller.
    """

    def __init__(self, receiver, reference, bands):
        super().__init__()
        require(
            isinstance(receiver, nn.Module)
            and all(not m.training for m in receiver.modules())
            and _tensor(reference, 1)
            and reference.min() > 0
            and _tensor(bands, 1)
            and reference.device == bands.device
            and bands.shape == (2,),
            "bad signed reference",
        )
        self.receiver = receiver
        self.register_buffer("reference", reference.float().detach().clone())
        self.register_buffer("bands", bands.float().detach().clone())
        require(
            finite(self.reference)
            and self.reference.min() > 0
            and finite(self.bands)
            and 0 <= self.bands[0] < self.bands[1],
            "bad scale range",
        )
        self.repair = nn.Identity()
        self.eval()

    def forward(self, neurons, states):
        require(
            isinstance(neurons, torch.Tensor)
            and neurons.ndim == 3
            and neurons.is_floating_point()
            and neurons.size(-1) == len(self.reference)
            and neurons.device == self.reference.device,
            "receiver width mismatch",
        )
        proposed = self.receiver(neurons, states)
        require(
            isinstance(proposed, torch.Tensor)
            and proposed.shape == neurons.shape
            and proposed.device == neurons.device
            and proposed.dtype == neurons.dtype,
            "unexpected response geometry",
        )
        with torch.autocast(neurons.device.type, enabled=False):
            aligned = neurons.float() * proposed.sign().float()
            change = self.repair(1.0 - _step(aligned / self.reference, self.bands))
            mixed = torch.lerp(neurons.float(), proposed.float(), change)
            return torch.where(
                (change == 0.0) | (proposed == neurons), neurons, mixed.to(neurons.dtype)
            )
