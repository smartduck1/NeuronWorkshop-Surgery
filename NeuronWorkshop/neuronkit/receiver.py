"""Matched counterfactual receivers with varying intervention strengths."""

from __future__ import annotations
import math
import torch
from .graft import _require
from .systems import finite, RidgeMap
from .refits import RegularizationPath


class CrossedReceiver:
    """One row for every world and every prompt. Include negative and absent states.

    The target of each intervention must be balanced over worlds at each
    prompt. No answering labels are needed. Fit maps a hidden vector back to
    the state inserted elsewhere. Verify transfer on unforced examples.
    """

    @torch.no_grad()
    def __init__(
        self, worlds, targets, *, strength=None, centering=1.0, weight=None, tolerance=1e-5
    ):
        _require(
            all(
                isinstance(z, torch.Tensor) and z.is_floating_point() and finite(z)
                for z in (worlds, targets)
            )
            and worlds.ndim == 3
            and min(worlds.shape) > 0
            and len(worlds) > 1
            and targets.ndim in (2, 3)
            and targets.size(0) == len(worlds)
            and targets.device == worlds.device
            and (targets.ndim == 2 or targets.size(1) == worlds.size(1)),
            "invalid or unmatched worlds",
        )
        _require(
            math.isfinite(centering)
            and centering >= 0
            and math.isfinite(tolerance)
            and 0 < tolerance < 0.01,
            "invalid contrast settings",
        )
        count = worlds.size(1)

        def check(x):
            _require(
                isinstance(x, torch.Tensor)
                and x.shape == (count,)
                and x.device == worlds.device
                and x.is_floating_point()
                and finite(x)
                and (x > 0).all(),
                "need positive factors for every prompt",
            )
            return x.double()[None, :, None]

        y = targets.double()
        if targets.ndim == 2:
            y = y[:, None, :].expand(-1, count, -1)
        if strength is not None:
            y = y * check(strength)
        _require(
            finite(y) and y.mean(0).abs().max() <= tolerance and (y.square().sum((0, 2)) > 0).all(),
            "unbalanced or empty interventions",
        )
        x = worlds.double()
        x = x + x.mean(0, keepdim=True) * (centering - 1.0)
        if weight is not None:
            scale = check(weight).sqrt()
            x = x * scale
            y = y * scale
        self.x = x.flatten(0, 1).contiguous()
        self.y = y.flatten(0, 1).contiguous().clone()
        _require(finite(self.x) and finite(self.y), "overflow in contrast fit")
        self.count = count

    def fit(self, *, ridge=0.01):
        return RidgeMap(self.x, ridge, borrowed=True).fit(self.y).float()

    def path(self, levels, *, max_bytes=512 * 1024**2):
        levels = tuple(levels)
        fitted = RegularizationPath(self.x, self.y, max_bytes=max_bytes)
        for i, w in fitted.solve(levels):
            for j, z in enumerate(w):
                v = z.float()
                _require(finite(v), "readout overflows")
                yield levels[i + j], v
