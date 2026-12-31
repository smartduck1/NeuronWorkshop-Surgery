"""Activation bounds for new SiLU(gate) * value channels on an L2 ball.

A screening tool. Double precision arithmetic, explicit headroom. No
interval arithmetic guarantee. Include the largest actual input norm
and test the physical kernel. The unit-ball assumption does not apply to
an arbitrary RMSNorm or a naturally unbounded residual stream.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .gated import _scale, _ok
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Headroom:
    limits: dict[str, torch.Tensor]
    fraction: torch.Tensor
    remaining: torch.Tensor
    storage: torch.dtype
    budget: float

    def report(self):
        return dict(
            rows=len(self.fraction),
            dtype=str(self.storage),
            budget=self.budget,
            peak={k: float(v.max()) for k, v in self.limits.items()},
            worst_ratio=float(self.fraction.max()),
            flagged=(self.fraction > 1).nonzero().flatten().tolist(),
        )

    def require(self):
        _require(self.fraction.max() <= 1, "activation budget exceeded")
        return self


@torch.no_grad()
def assess(gate, up, *, scale_gate=1.0, scale_up=1.0, radius=1.0, storage=None, reserve=0.125):
    """Estimate maximum raw and scaled activations along an L2 input ball.

    gate and up are [channels, inputs] stored weights, no biases. The SiLU
    bound uses the spectral radius of sym(g u.T), exactly the unconstrained
    maximum of |(x.g)(x.u)| on a unit sphere. This can be sharper than two
    unrelated norm bounds. 'remaining' is the extra absolute factor by which
    the post-matmul value scale could increase under these bounds, assuming
    no change to the gate or raw weights. Check the scaled tensors again
    after rounding. No checks of denominator accumulation or output projection.
    """
    _require(
        _ok(gate)
        and _ok(up)
        and gate.ndim == 2
        and gate.shape == up.shape
        and gate.device == up.device
        and gate.dtype == up.dtype
        and type(radius) in (float, int)
        and math.isfinite(radius)
        and radius > 0
        and type(reserve) in (float, int)
        and 0 <= reserve < 1,
        "invalid projection or L2 envelope",
    )
    dtype = gate.dtype if storage is None else storage
    _require(
        dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "unsupported storage",
    )
    budget = float(torch.finfo(dtype).max) * (1.0 - reserve)
    a = _scale(scale_gate, gate).abs()
    b = _scale(scale_up, up).abs()
    g, u = gate.double(), up.double()
    ng = g.norm(dim=1) * radius
    nu = u.norm(dim=1) * radius
    pair = (ng * nu + (g * u).sum(1).abs() * radius * radius) * 0.5
    v = dict(
        raw_gate=ng,
        raw_up=nu,
        gate_scale=a,
        up_scale=b,
        gate=ng * a,
        up=nu * b,
        product=pair * a * b,
    )
    all_bounds = torch.stack(list(v.values()))
    _require(finite(all_bounds), "bound overflow")
    used = all_bounds.amax(0)
    ratio = used / budget
    change = torch.stack([v[k] for k in ("up_scale", "up", "product")]).amax(0)
    fixed = torch.stack([v[k] for k in ("raw_gate", "raw_up", "gate_scale", "gate")]).amax(0)
    spare = torch.where(fixed > budget, 0.0, budget / change)
    _require(finite(ratio) and not spare.isnan().any(), "ratio overflow")
    return Headroom(v, ratio, spare, dtype, budget)
