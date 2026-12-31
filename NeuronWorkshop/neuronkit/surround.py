"""Suppress smooth backgrounds before reading out localized evidence.

Learn a nuisance span from paired background-only observations. At
inference only the current visual state is supplied. Use a held-out
clutter condition. Removing a span can also remove a real, broad subject.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn

from .stateflow import _tensor
from .object_store import require
from .systems import finite


class Residual(nn.Module):
    """Spatial projection optionally followed by bounded robust corrections.

    After subtracting a linear estimate, constrain the influence of large
    local residuals during each refinement. The input frame is untouched.
    No coordinate template or learned class label is needed.
    """

    def __init__(self, basis, *, steps=0, limit=1.75):
        super().__init__()
        require(
            _tensor(basis, 2)
            and 0 < len(basis) < basis.size(1)
            and type(steps) is int
            and 0 <= steps <= 24
            and type(limit) in (float, int)
            and math.isfinite(limit)
            and 0.25 <= limit <= 128,
            "bad nuisance model",
        )
        u = basis.float().detach().contiguous().clone()
        delta = u.double() @ u.double().T
        delta.diagonal().sub_(1.0)
        require(finite(delta) and delta.abs().max() < 2.0e-5, "expected orthonormal rows")
        self.register_buffer("basis", u)
        self.steps = steps
        self.limit = float(limit)
        self.eval()

    def forward(self, states):
        require(
            isinstance(states, torch.Tensor)
            and states.ndim >= 3
            and states.numel()
            and states.size(-2) == self.basis.size(1)
            and states.is_floating_point()
            and states.device == self.basis.device
            and self.basis.dtype == torch.float32,
            "invalid nuisance input",
        )
        with torch.autocast(states.device.type, enabled=False):
            x = states.float()
            u = self.basis
            # Matrix multiply, never instantiate a square spatial operator.
            z = x - u.T @ (u @ x)
            for _ in range(self.steps):
                strength = z.norm(dim=-1, keepdim=True)
                cap = strength.median(dim=-2, keepdim=True).values * self.limit
                clipped = z * (cap / strength.clamp_min(1.0e-15)).clamp_max(1.0)
                z = z - u.T @ (u @ clipped)
            return z


@dataclass(frozen=True)
class Model:
    transform: Residual
    report: dict


@torch.no_grad()
def learn(background, rank, *, steps=0, limit=1.75, batch=64, max_bytes=512 * 1024**2):
    """Fit on [scenes,sites,channels] where the intended foreground is absent."""
    require(
        _tensor(background, 3)
        and type(rank) is int
        and 1 <= rank < background.size(1)
        and type(batch) is int
        and batch > 0
        and type(max_bytes) is int,
        "bad background data",
    )
    n, p, q = background.shape
    need = 8 * (p * p * 8 + 5 * min(n, batch) * p * q)
    require(max_bytes >= need, "nuisance Gram matrix exceeds memory budget")
    gram = torch.zeros(p, p, dtype=torch.double, device=background.device)
    for x in background.split(batch):
        matrix = x.double().transpose(0, 1).reshape(p, -1)
        gram.addmm_(matrix, matrix.T)
    require(finite(gram), "overflow in nuisance Gram matrix")
    variance, directions = torch.linalg.eigh(gram)
    require(
        variance[-rank] > 1.0e-10 * variance[-1] and variance[-1] > 0 and finite(variance),
        "nuisance span is deficient",
    )
    transform = Residual(directions[:, -rank:].T, steps=steps, limit=limit)
    explained = variance[-rank:].sum() / variance.sum()
    return Model(
        transform,
        dict(
            shape=[n, p, q],
            rank=rank,
            share=float(explained),
            separation=float((variance[-rank] - variance[-rank - 1]) / variance[-rank]),
            estimate=need,
        ),
    )
