"""Preserve both sides of a joint MLP and audit the cost of their relative gain.

An angular bound can call for very large activations. Let s >= 1 be its
requested gain. Allocate fraction t of log(s) to decreasing the earlier
signal and the remainder to increasing the addition. The requested ratio
stays s until a competing bound wins. A strictly positive retention floor
limits reductions of the old write. Existing coefficients are never edited.
This changes *activity*. The loss of older function must be measured, even
if the physical channels all survive. Count rounding again at the projection.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from .object_store import require
from .coexist import Concordance, Merge


def _setting(v, lo, hi):
    return type(v) in (float, int) and math.isfinite(v) and lo <= v <= hi


class Shared(Merge):
    """Split only the gain required by joint activation.

    share=0 preserves the original write. share=1 avoids amplification of
    the new write until floor is reached. ceiling further limits the new
    gain and may sacrifice the angle. Silent new inputs never attenuate
    the prior. Track preserved, relative and retained in addition to the
    usual merge hooks. Measured gains are per step, shared across channels.
    """

    def __init__(self, old, *, share=0.5, floor=0.25, ceiling=128.0, **settings):
        require(
            _setting(share, 0.0, 1.0)
            and _setting(floor, 1.0e-4, 1.0)
            and _setting(ceiling, 1.0, 1.0e4),
            "invalid allocation",
        )
        controller = Concordance(**settings)
        require(controller.minimum == 1.0, "allocation requires unit minimum")
        super().__init__(old, controller)
        self.share = float(share)
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.retained = nn.Identity()
        self.preserved = nn.Identity()
        self.relative = nn.Identity()
        self.eval()

    def forward(self, left, right, columns):
        require(
            left.size(-1) >= self.old and columns.size(1) == left.size(-1) + right.size(-1),
            "unexpected merge geometry",
        )
        active = self.earlier(left[..., -self.old :])
        appended = self.incoming(right)
        projected = self.policy(active, appended, columns[:, -(self.old + right.size(-1)) :])
        with torch.autocast(appended.device.type, enabled=False):
            b = appended.float()
            # Use the largest single input as pivot. Taking a ratio of
            # squared norms could overflow for large but finite values.
            ix = b.abs().argmax(-1, keepdim=True)
            peak = b.gather(-1, ix).abs()
            scale = projected.gather(-1, ix).abs()
            unit = torch.ones_like(peak)
            high = torch.where(peak > 0.0, peak, unit)
            factor = torch.where(peak > 0.0, scale / high, unit).clamp(1.0, self.policy.maximum)
            retained = self.retained(factor.pow(-self.share).clamp(min=self.floor, max=1.0))
            if self.share == 0.0 and self.ceiling >= self.policy.maximum:
                boosted = projected
                applied = factor
            else:
                applied = (factor * retained).clamp(min=1.0, max=self.ceiling)
                boosted = b * applied
            actual = self.relative(applied / retained)
            keep = self.preserved(active.float() * retained)
            require(
                bool(
                    torch.isfinite(keep).all()
                    & torch.isfinite(boosted).all()
                    & torch.isfinite(actual).all()
                ),
                "nonfinite joint signal",
            )
        return torch.cat((left[..., : -self.old], keep), -1), self.used(boosted)
