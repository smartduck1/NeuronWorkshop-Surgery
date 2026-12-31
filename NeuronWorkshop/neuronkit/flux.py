"""Write normalized activation targets without bypassing shared L2 competition.

A raw signal copied into a unit-normalized expansion can be diminished
by orders of magnitude. If a is the unchanged tile and y is the desired
post-normalization signal, write b = y sqrt((||a||²+eps)/(1-||y||²)).
The residual budget for the old tile is still at most 1-||y||². There
is no claim of harmlessness. Guard the magnitude and test the old path.
"""

from __future__ import annotations
from contextlib import contextmanager
import math
import torch
from torch import nn
from .object_store import require
from .tiles import TiledMLP


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _pair(power, x):
    return (
        isinstance(power, torch.Tensor)
        and isinstance(x, torch.Tensor)
        and x.numel() > 0
        and x.ndim >= 2
        and x.shape[:-1] == power.shape[:-1]
        and power.size(-1) == 1
        and x.dtype == power.dtype
        and x.device == power.device
        and x.dtype in (torch.float32, torch.float64)
    )


def encode(power, raw):
    """power is the old tile's squared norm including strictly positive epsilon."""
    require(_pair(power, raw), "incompatible power and activation")
    return raw * torch.rsqrt(power + raw.square().sum(-1, keepdim=True))


def deliver(power, target, *, radius=0.1):
    """Inverse on an open ball with a per-position norm cap. Supply finite positive power."""
    require(
        _pair(power, target) and _positive(radius) and 1.0e-12 <= radius <= 0.9999,
        "invalid target and power",
    )
    norm = target.norm(dim=-1, keepdim=True)
    q = target * (radius / norm.clamp_min(radius))
    return q * torch.sqrt(power / (1.0 - q.square().sum(-1, keepdim=True)))


class Budget(nn.Module):
    """Expose normalized channel values for intervention through tap.

    An untouched position returns its original raw activities bit for bit,
    even if their length lies outside the user radius. An edited position
    replaces the whole specified tile. Use only with a single normalization.
    """

    def __init__(self, epsilon, *, radius=0.1):
        super().__init__()
        require(
            _positive(epsilon)
            and epsilon >= 1.0e-30
            and _positive(radius)
            and 1.0e-12 <= radius <= 0.9999,
            "invalid L2 budget",
        )
        self.epsilon = float(epsilon)
        self.radius = radius
        self.tap = nn.Identity()
        self.eval()

    def forward(self, core, raw):
        require(
            isinstance(core, torch.Tensor)
            and isinstance(raw, torch.Tensor)
            and raw.ndim >= 2
            and core.shape[:-1] == raw.shape[:-1]
            and core.numel() > 0
            and core.device == raw.device
            and core.dtype == raw.dtype
            and core.dtype in (torch.float32, torch.float64),
            "misaligned tiles",
        )
        with torch.autocast(core.device.type, enabled=False):
            power = core.square().sum(-1, keepdim=True) + self.epsilon
            original = encode(power, raw)
            changed = self.tap(original.clone())
            require(
                isinstance(changed, torch.Tensor)
                and changed.shape == raw.shape
                and changed.dtype == raw.dtype
                and changed.device == raw.device,
                "tap changed geometry",
            )
            alternative = deliver(power, changed, radius=self.radius)
            return torch.where((original == changed).all(-1, keepdim=True), raw, alternative)


@contextmanager
def attach(tile, *, radius=0.1):
    """Add a normalized tap on an exclusively held unbanked TiledMLP.

    The hook is temporary. For compiled graphs use Budget.forward before
    the shared normalization instead. Do not change an active cache.
    """
    require(
        type(tile) is TiledMLP
        and tile.legacy is None
        and not tile.training
        and "_combine" not in vars(tile)
        and not hasattr(tile, "l2_budget"),
        "expected unused, unbanked eval tile",
    )
    module = Budget(float(tile.original.ffn_sub_norm.eps), radius=radius)
    combined = tile._combine

    def wrap(a, b, dtype, project):
        return combined(a, module(a, b), dtype, project)

    tile.add_module("l2_budget", module)
    try:
        tile._combine = wrap
        try:
            yield module.tap
        finally:
            del tile._combine
    finally:
        del tile.l2_budget
