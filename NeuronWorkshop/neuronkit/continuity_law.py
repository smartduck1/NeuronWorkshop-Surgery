"""Check object persistence with a low-rank invariant of the proposed action.

A mismatch in the invariant is evidence against the single-object
constant-velocity model. A matching invariant need not identify a subject.
Pool energies over channels and sites, together with the pairwise appearance
features. Fit with positive and negative examples of the same movement.
"""

from __future__ import annotations
import torch
from .object_store import require
from .integrals import Fixed
from .continuity import Portrayal


def _signature(delta, stationary):
    a = delta.square().sum(2)
    b = stationary.square().sum(2)
    c = delta.square().sum(1)
    d = stationary.square().sum(1)
    scale = a.sum(1).clamp_min(1.0e-15)
    values = [
        b.sum(1) / scale,
        b.amax(1) / a.amax(1).clamp_min(1.0e-15),
        d.amax(1) / c.amax(1).clamp_min(1.0e-15),
        ((b * a).sum(1) / (b.square().sum(1) * a.square().sum(1)).clamp_min(1.0e-30).sqrt()),
        ((c * d).sum(1) / (c.square().sum(1) * d.square().sum(1)).clamp_min(1.0e-30).sqrt()),
        (d / c.clamp_min(1.0e-15)).median(1).values,
        d.median(1).values / c.median(1).values.clamp_min(1.0e-15),
        b.median(1).values / a.mean(1).clamp_min(1.0e-15),
    ]
    return torch.log1p(100.0 * torch.stack(values, dim=1))


class Laws(Portrayal):
    """Appearance with 24 extra coordinates from the action invariant.

    Supply a Fixed module compiled for this *exact* motion bank. Supply
    unaltered metric channels with the same convention as Portrayal.
    The invariant is computed before changing the channel metric.
    """

    width = 120

    def __init__(self, metrics, projection):
        super().__init__(metrics)
        require(
            isinstance(projection, Fixed)
            and projection.left.dtype == torch.float32
            and projection.left.device == self.metrics.device
            and projection.right.size(2) == self.metrics.size(1),
            "invalid persistence projection",
        )
        self.projection = projection
        self.eval()

    def forward(self, past, current, slot, *, motion, max_bytes=256 * 1024**2):
        base = super().forward(past, current, slot, motion=motion, max_bytes=max_bytes)
        require(len(self.projection.left) == len(motion.bank.left), "different number of actions")
        with torch.autocast(past.device.type, enabled=False):
            d = current - past
            v = self.projection(d, slot, max_bytes=max_bytes)
            evidence = [_signature(d, v)]
            for metric in self.metrics:
                evidence.append(_signature(d @ metric, v @ metric))
            return torch.cat([base, *evidence], dim=1)
