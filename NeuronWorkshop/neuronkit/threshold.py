"""Use the partner row of a gated unit as a local reference, without adding a bias or route."""

import math
import torch
from .graft import _require
from .envelope import _matrix


@torch.no_grad()
def relative_gate(gate, partner, *, threshold, scale=1.0):
    """G' = scale * (G - threshold * U) for rows with matching effective scales.
    A positive partner is required for the usual ratio interpretation. Check controls separately.
    """
    _require(
        _matrix(gate)
        and _matrix(partner)
        and gate.shape == partner.shape
        and gate.device == partner.device
        and gate.dtype == partner.dtype,
        "aligned input projections required",
    )
    _require(
        math.isfinite(scale)
        and scale > 0
        and math.isfinite(threshold)
        and threshold >= 0,
        "invalid adjustment",
    )
    p = (scale * (gate.float() - threshold * partner.float())).to(gate.dtype)
    _require(torch.isfinite(p).all(), "storage overflow")
    return p.contiguous()
