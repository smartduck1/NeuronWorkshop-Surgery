"""Fit one common weight edit to the union of two or more earlier success sets."""

import torch
from .margin import margins, disjoint_directions
from .graft import _require


def protect(truth, *predictions):
    _require(
        len(predictions) > 0
        and truth.ndim == 1
        and truth.numel() > 0
        and all(
            p.shape == truth.shape and p.device == truth.device for p in predictions
        ),
        "supply aligned predictions",
    )
    return torch.stack([truth == p for p in predictions]).any(0)


@torch.enable_grad()
def drive_step(score, truth, width, *, target=1.2, trust=0.15, steps=24):
    """score(delta) must map [cases,width] drives to differentiable [cases,vocabulary] logits."""
    _require(
        truth.ndim == 1
        and truth.numel() > 0
        and width > 0
        and steps > 0
        and target > 0
        and trust > 0,
        "invalid bounds",
    )
    offset = torch.zeros((len(truth), width), device=truth.device)
    for _ in range(steps):
        trial = offset.detach().requires_grad_(True)
        value = margins(score(trial), truth)
        if value.min() >= target * 0.97:
            break
        gradient = torch.autograd.grad(value.sum(), trial)[0]
        _require(torch.isfinite(gradient).all(), "nonfinite derivative")
        gap = (target - value.detach()).clamp_min(0)
        move = gradient * (gap / gradient.square().sum(1).clamp_min(1e-4))[:, None]
        offset += move / (move.norm(dim=1, keepdim=True) / trust).clamp_min(1.0)
    return offset


@torch.no_grad()
def fold_repair(
    inputs,
    protected,
    margin,
    change,
    *,
    background=None,
    minimum=0.42,
    pin_below=2.0,
    ridge=0.13,
):
    """Select weak rows in ascending example order. Return the shared delta in nn.Linear weight layout."""
    _require(
        0 <= minimum < pin_below
        and inputs.ndim == 2
        and protected.dtype == torch.bool
        and protected.shape == margin.shape == (len(inputs),)
        and torch.isfinite(margin).all(),
        "invalid replay panel",
    )
    weak = protected & (margin < minimum)
    pins = protected & ~weak & (margin < pin_below)
    _require(
        change.ndim == 2
        and change.size(0) == int(weak.sum())
        and change.size(1) > 0
        and torch.isfinite(change).all(),
        "one finite adjustment per weak example",
    )
    if not weak.any():
        return inputs.new_zeros(change.size(1), inputs.size(1)), {"targets": 0}
    background = inputs if background is None else torch.cat([inputs, background])
    directions, report = disjoint_directions(
        inputs[weak], background, pins=inputs[pins] if pins.any() else None, ridge=ridge
    )
    return (directions @ change.float()).T.contiguous(), report
