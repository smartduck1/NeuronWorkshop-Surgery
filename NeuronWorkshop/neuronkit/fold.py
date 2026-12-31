"""Fold a low-dimensional shared state into plain native SwiGLU matrices on an isolated copy."""

import math
from copy import deepcopy
import torch
from torch import nn
from .feedback import Edge
from .graft import _require


@torch.no_grad()
def fold_swiglu(block, gate, up, factors, axes, *, gain=1.0):
    """gate/up [new, input], factors [new, rank], axes [rank, output]."""
    _require(
        not block.training and math.isfinite(gain), "eval mode and finite gain required"
    )
    items = [getattr(block, k, None) for k in ("gate_proj", "up_proj", "down_proj")]
    _require(
        all(type(m) is nn.Linear and m.bias is None and not m.training for m in items),
        "three bias-free eval-mode projections required",
    )
    g, u, d = items
    _require(
        len({m.weight.untyped_storage().data_ptr() for m in items}) == 3,
        "shared storage is unsupported",
    )
    _require(
        g.weight.shape == u.weight.shape
        and g.out_features == d.in_features
        and all(
            m.weight.device == g.weight.device
            and m.weight.dtype == g.weight.dtype
            and not m.weight.is_meta
            for m in items
        ),
        "incompatible projections",
    )
    _require(
        all(
            torch.is_tensor(x)
            and x.ndim == 2
            and x.is_floating_point()
            and torch.isfinite(x).all()
            for x in [gate, up, factors, axes]
        ),
        "finite matrices required",
    )
    n = gate.shape[0]
    _require(
        n > 0
        and gate.shape == up.shape
        and gate.size(1) == g.in_features
        and factors.size(0) == n
        and factors.size(1) == axes.size(0) > 0
        and axes.size(1) == d.out_features,
        "shape mismatch",
    )
    _require(
        not hasattr(block, "suv_gate") and not hasattr(block, "suv_up"),
        "per-cell scales require an architecture-specific implementation",
    )
    a, b = [
        t.detach().to(device=g.weight.device, dtype=torch.float32).contiguous().clone()
        for t in (factors, axes)
    ]
    out = deepcopy(block)
    for layer, extra, dim in [
        (out.gate_proj, gate, 0),
        (out.up_proj, up, 0),
        (out.down_proj, (b.T @ a.T) * gain, 1),
    ]:
        value = torch.cat([layer.weight.detach(), extra.detach().to(layer.weight)], dim)
        _require(torch.isfinite(value).all(), "nonfinite new weights")
        layer.weight = nn.Parameter(value, requires_grad=False)
        layer.out_features, layer.in_features = value.shape
    if hasattr(out, "intermediate_size"):
        out.intermediate_size = d.in_features + n
    e = Edge(out.down_proj, d.in_features, a, b, gain)
    e.validate()
    return out, e
