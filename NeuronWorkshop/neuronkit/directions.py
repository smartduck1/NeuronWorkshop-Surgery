"""Fit shared changes to outgoing columns from local answer gradients.

Input gradients are per example, after the row's measured strength has
been included. Each example uses just one column. Project out radial
directions if a downstream normalization makes them ineffective. Trust
radii constrain steps, not claims. Re-evaluate real decisions after each.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import finite
from .graft import _require


@dataclass(frozen=True)
class Move:
    weight: torch.Tensor
    expected: torch.Tensor
    scales: torch.Tensor
    predicted_shortfall: torch.Tensor


def _tensor(x, n):
    return isinstance(x, torch.Tensor) and x.is_floating_point() and x.ndim == n and finite(x)


@torch.no_grad()
def steer(
    weight,
    gradients,
    columns,
    improve,
    *,
    radius=0.1,
    damping=0.01,
    iterations=48,
    sphere=True,
    max_bytes=256 * 1024**2,
):
    """Regularized half-space fit in a trust region per output column.

    weight [features, channels]. gradients [cases, features] differentiates
    a scalar per case with respect to that case's active column. improve
    is the signed change requested for each row, negative for permitted loss.
    Fits the minimum-squared-movement dual with ridge on the multipliers.
    radius is absolute if sphere=False, relative to each column otherwise.
    When sphere=True final steps are rotations, capped by chord length.
    expected includes rounding to weight dtype. A clipped or inconsistent
    problem can have positive predicted_shortfall. Always check it.
    """
    _require(
        _tensor(weight, 2)
        and _tensor(gradients, 2)
        and _tensor(improve, 1)
        and weight.size(0) == gradients.size(1)
        and len(gradients) == len(improve)
        and isinstance(columns, torch.Tensor)
        and columns.dtype == torch.long
        and columns.shape == improve.shape
        and columns.min() >= 0
        and columns.max() < weight.size(1)
        and weight.device == gradients.device == columns.device == improve.device,
        "bad steering panel",
    )
    _require(
        type(max_bytes) is int
        and max_bytes > 0
        and type(iterations) is int
        and iterations > 0
        and type(sphere) is bool
        and all(type(u) in (int, float) and math.isfinite(u) and u > 0 for u in (radius, damping))
        and (not sphere or radius <= 1.0),
        "invalid trust radius or solver controls",
    )
    largest = int(columns.bincount().max())
    _require(
        8
        * (
            3 * largest**2
            + 6 * largest * (weight.size(0) + 8)
            + 3 * weight.numel()
            + 6 * len(columns)
        )
        <= max_bytes,
        "steering workspace exceeds budget",
    )
    out = weight.detach().clone()
    scales = weight.new_ones(weight.size(1), dtype=torch.double)
    expected = improve.new_empty(len(improve), dtype=torch.double)
    for j in columns.unique().tolist():
        ids = columns == j
        baseline = weight[:, j].double()
        x = gradients[ids].double()
        threshold = improve[ids].double()
        if sphere:
            norm = baseline.norm()
            _require(finite(norm) and norm > 0, "undefined column direction")
            unit = baseline / norm
            a = x - (x @ unit)[:, None] * unit
        else:
            a = x
        scale = a.norm(dim=1)
        use = scale > 1.0e-12 * scale.max()
        _require(finite(scale), "gradient norm overflow")
        if not use.any():
            expected[ids] = 0.0
            continue
        h = a[use] / scale[use, None]
        demand = threshold[use] / scale[use]
        gram = h @ h.T
        gram.diagonal().add_(damping)
        eta = 0.999 / gram.abs().sum(1).amax()
        v = torch.zeros_like(demand)
        u = v
        t = 1.0
        for _ in range(iterations):
            nxt = (u + eta * (demand - gram @ u)).clamp_min_(0.0)
            t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
            u = nxt + (nxt - v) * ((t - 1) / t2)
            v = nxt
            t = t2
        step = v @ h
        _require(finite(step), "nonfinite trust step")
        limit = norm * radius if sphere else step.new_tensor(radius)
        ratio = (limit / step.norm().clamp_min(1e-300)).clamp_max(1.0)
        for _ in range(16):
            proposal = baseline + step * ratio
            if sphere:
                proposal = proposal * (norm / proposal.norm())
            actual = proposal.to(out)
            if (actual.double() - baseline).norm() <= limit:
                out[:, j] = actual
                break
            ratio = ratio * 0.5
        else:
            ratio = 0.0
        scales[j] = ratio
        expected[ids] = x @ (out[:, j].double() - baseline)
    _require(finite(out) and finite(expected) and finite(scales), "unstorable proposal")
    shortfall = (improve.double() - expected).clamp_min(0.0)
    _require(finite(shortfall), "shortfall overflow")
    return Move(out, expected, scales, shortfall)
