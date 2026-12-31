"""Separate a common timing direction from opposing gated interaction rows."""

import torch
from .graft import _require
from .envelope import _matrix


def decompose(gate_rows, *, tolerance=0.002):
    """Input rows in native [2N,width] order from forecast_rows, positive then negative."""
    _require(
        _matrix(gate_rows) and len(gate_rows) % 2 == 0, "expected paired gate rows"
    )
    left, right = gate_rows.float().chunk(2)
    mids = (left + right) * 0.5
    center = mids.mean(0, keepdim=True)
    drift = (mids - center).norm(dim=1).max()
    _require(
        drift <= tolerance * gate_rows.float().norm(dim=1).mean().clamp_min(1e-6),
        "rows do not share an event direction",
    )
    return center, gate_rows.float() - center


@torch.no_grad()
def retime(gate_rows, direction):
    """Replace just the event direction, keeping the original row contrasts."""
    _, contrast = decompose(gate_rows)
    _require(
        _matrix(direction)
        and direction.shape == (1, contrast.size(1))
        and direction.device == contrast.device,
        "expected a single timing direction",
    )
    v = (contrast + direction.float()).to(gate_rows.dtype)
    _require(torch.isfinite(v).all(), "timing edit exceeds dtype")
    return v.contiguous()
