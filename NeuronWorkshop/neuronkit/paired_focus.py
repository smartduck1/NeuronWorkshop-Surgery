"""Assess identity at the sites which actually participated in a change.

An object departing one patch and arriving in another produces two signed
innovations. Move the earlier one through the candidate operator, then
weight evidence by the energy shared between these innovations. Compare
appearance errors with a robust background estimate in three channel
metrics. The descriptor contains no absolute positions, object IDs,
target classes, future images, token IDs or hard-coded motion grid.
"""

from __future__ import annotations
import torch
from .motion_check import Consistent
from .continuity import Portrayal
from .object_store import require


def _features(left, right, origin, target, transport, change):
    eps = 1.0e-12

    def power(x):
        return x.square().sum(-1)

    u, v = power(transport), power(change)
    overlap = (u * v).clamp_min(0.0).sqrt()
    median = overlap.median(1, keepdim=True).values
    support = (overlap - median).clamp_min(0.0)
    peak = support.amax(1, keepdim=True).clamp_min(eps)
    w = support / peak
    # Compare the transported views and local residuals. Remove the
    # median global color shift only in a separate channel.
    difference = left - right
    corrected = difference - difference.median(1, keepdim=True).values
    foreground = origin - target
    nm = power(left) + power(right)
    contrast = power(origin) + power(target)
    motion = u + v
    shape = power(transport + change)
    measures = (power(difference), power(corrected), power(foreground), shape)
    rows = [
        torch.log1p(w.sum(1)),
        torch.log1p((peak[:, 0] / median[:, 0].clamp_min(eps)).clamp_max(1.0e12)),
    ]
    for weight in (w, w.pow(3)):
        total = weight.sum(1).clamp_min(eps)

        def mean(a):
            return (a * weight).sum(1) / total

        mass = mean(motion).clamp_min(eps)
        level = mean(contrast).clamp_min(eps)
        direct = mean(nm).clamp_min(eps)
        rows.extend(
            (
                torch.log1p(level / mass),
                torch.log1p(direct / mass),
                mean(2.0 * overlap / motion.clamp_min(eps)),
                mean(2.0 * (origin * target).sum(2) / contrast.clamp_min(eps)),
            )
        )
        for measure in measures:
            value = mean(measure)
            normal = measure.median(1).values.clamp_min(eps)
            rows.extend(
                (
                    torch.log1p(value / normal),
                    torch.log1p(100.0 * value / mass),
                    torch.log1p(100.0 * value / level),
                )
            )
    return torch.stack(rows, 1)


class Local(Portrayal):
    """A 102-channel representation compatible with continuity.learn.

    Use with a registered movement bank and matched background negatives.
    Multiple simultaneous objects, occlusion, changing texture and camera
    motion can give misleading evidence. Recalibrate over these controls.
    """

    width = 102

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
            "incompatible foreground features",
        )
        motion._check(past, current, max_bytes)
        require(
            bool(((slot >= 0) & (slot < len(motion.bank.left))).all())
            and max_bytes >= 4 * len(past) * (80 * past.size(1) * past.size(2) + 4096),
            "wrong operator or workspace exceeded",
        )
        with torch.autocast(past.device.type, enabled=False):
            a = motion.bank.left.index_select(0, slot)
            b = motion.bank.right.index_select(0, slot)
            first, last = motion.contrast(torch.cat((past, current))).chunk(2)
            movement = current - past
            xs = (a @ past @ b, current, a @ first @ b, last, a @ movement @ b, movement)
            values = [_features(*xs)]
            for metric in self.metrics:
                values.append(_features(*(item @ metric for item in xs)))
            return torch.cat(values, 1)


class Joined(Local):
    """Use ordinary aligned saliency and temporal overlap as separate inputs."""

    width = 198

    def forward(self, past, current, slot, *, motion, max_bytes=256 * 1024**2):
        a = Portrayal.forward(self, past, current, slot, motion=motion, max_bytes=max_bytes)
        b = Local.forward(
            self,
            past,
            current,
            slot,
            motion=motion,
            max_bytes=max_bytes - a.numel() * a.element_size(),
        )
        return torch.cat((a, b), 1)
