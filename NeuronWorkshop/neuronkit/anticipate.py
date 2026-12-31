"""Infer a motion from two hidden observations and forecast the next state.

A bank of learned bilateral maps competes with a stationary hypothesis.
Estimate motion on contrast, then transport the measured temporal residual.
For latent frames x[t] = b + f[t] and f[t+1] = A(f[t]), the update
x[t] + A(x[t]-x[t-1]) cancels any static additive background b exactly.
No flow label, answer token, position grid or future sample is consumed.

The hypothesis is constant motion for one step. Repeated textures, scene
cuts, exposure changes and occlusion can defeat it. The margin is a
diagnostic, not a probability. This module can abstain on ambiguous pairs.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from .bilateral import Transition
from .surround import Residual
from .object_store import require


def _level(signal, bounds):
    return ((signal - bounds[0]) / (bounds[1] - bounds[0])).clamp(0.0, 1.0)


class Anticipate(nn.Module):
    """Motion from consecutive [batch, sites, channels] observations.

    fit is the required normalized match to the observed frame, lead the
    required margin above the runner-up (including doing nothing). In each
    pair of thresholds the lower bound is off and the upper fully on.
    factor caps forecast norm relative to both observed norms. Inputs and
    all stored coefficients are finite float32. Supply a separately learned
    spatial Residual filter with the same number of sites when needed.
    """

    def __init__(self, bank, *, contrast=None, fit=(0.6, 0.8), lead=(0.03, 0.1), factor=1.35):
        super().__init__()
        require(
            type(bank) is Transition
            and bank.left.dtype == bank.right.dtype == torch.float32
            and not any(v.training for v in bank.modules())
            and (
                contrast is None
                or isinstance(contrast, Residual)
                and not contrast.training
                and contrast.basis.device == bank.left.device
                and contrast.basis.size(1) == bank.left.size(1)
            )
            and all(
                type(b) in (tuple, list)
                and len(b) == 2
                and all(type(k) in (int, float) and math.isfinite(k) for k in b)
                and 0 <= b[0] < b[1]
                for b in (fit, lead)
            )
            and fit[1] <= 1
            and lead[1] <= 2
            and type(factor) in (int, float)
            and 1.0 <= factor <= 4.0,
            "invalid motion bank, residual dimensions or evidence bounds",
        )
        self.bank = bank
        self.contrast = contrast if contrast is not None else nn.Identity()
        self.shape = (bank.left.size(1), bank.right.size(1))
        levels = bank.left.new_tensor([fit, lead])
        require((levels[:, 0] < levels[:, 1]).all(), "unrepresentable evidence bounds")
        self.register_buffer("levels", levels)
        self.factor = float(factor)
        self.match = nn.Identity()
        self.impulse = nn.Identity()
        self.innovation = nn.Identity()
        self.predicted = nn.Identity()
        self.eval()

    def _check(self, past, current, limit):
        require(
            isinstance(past, torch.Tensor)
            and len(past.shape) == 3
            and len(past) > 0
            and isinstance(current, torch.Tensor)
            and past.shape == current.shape
            and past.shape[1:] == self.shape
            and past.device == current.device == self.levels.device
            and past.dtype == current.dtype == self.levels.dtype == torch.float32
            and type(limit) is int
            and limit > 0,
            "invalid temporal fields",
        )
        n, h, w = past.shape
        k = len(self.bank.left)
        # Inference workspace estimate excludes backend scratch, saved tape
        # for gradient calculations and system allocator reservations.
        require(
            limit >= 4 * n * ((30 + 7 * k) * h * w + 16 * (k + 1) + k * (h * h + w * w)),
            "prediction workspace exceeded",
        )

    def compare(self, past, current, *, max_bytes=256 * 1024**2):
        """Return [batch,1+actions], stationary first. Equivalent to
        1 - relative squared error with a common symmetric denominator.
        """
        self._check(past, current, max_bytes)
        with torch.autocast(current.device.type, enabled=False):
            x, y = self.contrast(torch.cat((past, current), dim=0)).chunk(2, 0)
            motions = self.bank.left @ x[:, None] @ self.bank.right
            denominator = (x.square().sum((-2, -1)) + y.square().sum((-2, -1))).clamp_min(1.0e-20)
            still = (x * y).sum((-2, -1), keepdim=False)[:, None]
            shifted = (motions * y[:, None]).sum((-2, -1))
            return self.match(
                (2.0 * torch.cat([still, shifted], 1) / denominator[:, None]).clamp(-1.0, 1.0)
            )

    def choose(self, scores):
        require(
            isinstance(scores, torch.Tensor)
            and scores.ndim == 2
            and len(scores) > 0
            and scores.size(1) == len(self.bank.left) + 1
            and scores.device == self.levels.device
            and scores.dtype == self.levels.dtype == torch.float32,
            "invalid candidate scores",
        )
        peaks, ids = scores.topk(2, dim=1, sorted=True)
        best = peaks[:, :1]
        confidence = _level(best, self.levels[0]) * _level(best - peaks[:, 1:], self.levels[1])
        # Ties produce zero because the minimum lead is nonnegative.
        rates = torch.zeros_like(scores).scatter_(1, ids[:, :1], confidence)
        return self.impulse(rates[:, 1:].contiguous())

    def project(self, past, current, rates, *, max_bytes=256 * 1024**2):
        self._check(past, current, max_bytes)
        require(
            isinstance(rates, torch.Tensor)
            and rates.shape == (len(current), len(self.bank.left))
            and rates.dtype == current.dtype
            and rates.device == current.device,
            "wrong prediction strengths",
        )
        with torch.autocast(current.device.type, enabled=False):
            a = rates.clamp(0.0, 1.0)
            strength = a.sum(1, keepdim=True)
            delta = current - past
            # Transition.advance interpolates low activity with identity.
            # Here unused weight must produce NO forecast increment.
            proposal = self.bank.advance(delta, a / strength.clamp_min(1.0e-20))
            gain = strength.clamp_max(1.0)[..., None]
            change = self.innovation(proposal * gain)
            forecast = current + change
            ceiling = self.factor * torch.maximum(
                past.norm(dim=(-2, -1), keepdim=True), current.norm(dim=(-2, -1), keepdim=True)
            )
            scale = (
                ceiling / forecast.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0e-20)
            ).clamp_max(1.0)
            value = torch.where(gain > 0.0, forecast * scale, current)
            return self.predicted(value)

    def forward(self, past, current, *, max_bytes=256 * 1024**2):
        scores = self.compare(past, current, max_bytes=max_bytes)
        return self.project(past, current, self.choose(scores), max_bytes=max_bytes)
