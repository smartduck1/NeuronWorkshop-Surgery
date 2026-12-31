"""Fit a small joint change to directional score gradients."""

import math
import torch
from .graft import _require


@torch.no_grad()
def margin_step(
    gradients, margins, *, target=0.8, budget=0.015, ridge=0.005, steps=125, max_elements=4_194_304
):
    """Return a bounded step and predicted gaps. Linear predictions require full verification."""
    _require(
        gradients.ndim == 2
        and min(gradients.shape) > 0
        and gradients.is_floating_point()
        and torch.isfinite(gradients).all(),
        "finite gradients required",
    )
    _require(
        margins.shape == (len(gradients),)
        and margins.device == gradients.device
        and torch.isfinite(margins).all(),
        "unaligned margins",
    )
    _require(
        all(math.isfinite(v) and v > 0 for v in (target, budget, ridge))
        and type(steps) is int
        and steps > 0
        and type(max_elements) is int
        and max_elements >= len(gradients),
        "invalid bounds",
    )
    g = gradients.float()
    scale = g.norm(dim=1).clamp_min(1e-7)
    a = g / scale[:, None]
    y = (target - margins.float()) / scale
    # Keep the same row-sum step bound, even when the full Gram would exceed the budget.
    if len(a) ** 2 <= max_elements:
        gram = a @ a.T
        gram.diagonal().add_(ridge)
        rate = 1.0 / gram.abs().sum(1).max().clamp_min(1.0)

        def action(z):
            return gram @ z
    else:
        width = max_elements // len(a)
        bound = a.new_ones(())
        for i in range(0, len(a), width):
            block = a[i : i + width] @ a.T
            block[:, i:].diagonal().add_(ridge)
            bound = torch.maximum(bound, block.abs_().sum(1).amax())
            del block
        rate = bound.reciprocal()

        def action(z):
            return a @ (a.T @ z) + ridge * z

    dual = torch.zeros_like(y)
    for _ in range(steps):
        dual = (dual + rate * (y - action(dual))).clamp_min_(0.0)
    change = a.T @ dual
    change = change / (change.square().mean().sqrt() / budget).clamp_min(1.0)
    projected = margins.float() + g @ change
    _require(torch.isfinite(projected).all(), "nonfinite estimate")
    return change, dict(
        rms=float(change.square().mean().sqrt()),
        predicted_minimum=float(projected.min()),
        unresolved=int((projected <= 0).sum()),
        flat=int((scale <= 1e-7).sum()),
    )
