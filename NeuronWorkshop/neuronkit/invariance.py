"""Find neural contrasts which survive changes inside paired families.

For family g, delta_g is its mean positive minus negative activation.
Divide each delta by sqrt(number of families) to form D. Center each
arm separately within its family. Scale those residuals to give each arm
and family equal weight and stack as R. The j-th feature maximizes

    ||D v||^2 / (||R v||^2 + ridge * ||v||^2)

subject to metric orthogonality to earlier features. No assumption that
the sign of a useful effect is shared by every family. Learn a signed
gate in this space. Product of two fitted weight matrices can be folded
into the host before re-evaluation. No family label enters inference.

This supervised statistic uses observed nuisance variation. Contrasts can
still follow accidental wording or miss a negative family. Always test
novel groups as well as counterexamples in the original network.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .systems import RidgeMap, finite
from .stateflow import _tensor
from .object_store import require


@dataclass(frozen=True)
class Invariants:
    weight: torch.Tensor
    energy: torch.Tensor
    labels: torch.Tensor
    counts: torch.Tensor
    report: dict

    def project(self, x):
        require(
            _tensor(x, 2) and x.device == self.weight.device and x.size(1) == self.weight.size(1),
            "wrong activation geometry",
        )
        z = x.to(self.weight) @ self.weight.T
        require(finite(z), "projected features overflowed")
        return z

    def fold(self, vectors, *, dtype=torch.float32):
        """Rows in feature space to rows on the original activations."""
        require(
            _tensor(vectors, 2)
            and vectors.device == self.weight.device
            and vectors.size(1) == len(self.weight)
            and dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16),
            "wrong feature geometry",
        )
        z = (vectors.to(self.weight) @ self.weight).to(dtype)
        require(finite(z), "folded weights overflowed")
        return z


def _arm(x, groups, mass):
    total = x.new_zeros(len(mass), x.size(1), dtype=torch.float64)
    wide = x.double()
    mean = total.index_add_(0, groups, wide) / mass[:, None]
    residual = wide - mean[groups]
    residual = residual / (2.0 * len(mass) * mass[groups]).sqrt()[:, None]
    return mean, residual


@torch.no_grad()
def learn(on, off, groups, *, ridge=0.01, rank=None, relative=1.0e-8, max_bytes=1024**3):
    """Compute the eigenproblem on families only and validate both metrics.

    ridge is in squared activation units. Use repeats from every arm.
    max_bytes bounds the estimated major work tensors, excluding backend
    and solver scratch. Increase ridge if numerical rechecking fails.
    """
    require(
        _tensor(on, 2)
        and _tensor(off, 2)
        and on.shape == off.shape
        and on.device == off.device
        and isinstance(groups, torch.Tensor)
        and groups.device == on.device
        and groups.shape == (len(on),)
        and groups.dtype == torch.long
        and type(max_bytes) is int
        and (rank is None or (type(rank) is int and rank >= 1))
        and all(type(x) in (int, float) and math.isfinite(x) for x in (ridge, relative))
        and 0 < ridge
        and 0.0 < relative < 1.0,
        "invalid paired variation",
    )
    n, d = on.shape
    require(max_bytes >= 8 * (8 * n + 4 * d), "insufficient pairing budget")
    ids, groups, count = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
    g = len(ids)
    need = 8 * (12 * n * d + 12 * g * d + 28 * g * g + 4 * min(2 * n, d) ** 2 + 12 * n)
    require(
        need <= max_bytes and count.min() >= 2, "need repeats and a sufficient workspace budget"
    )
    pos, a = _arm(on, groups, count.double())
    neg, b = _arm(off, groups, count.double())
    delta = (pos - neg) / math.sqrt(g)
    stats = torch.cat([a, b])
    require(finite(delta) and finite(stats), "unsafe group statistics")
    solve = RidgeMap(stats, ridge, borrowed=True, precision=torch.float64)
    response = solve.inverse(delta.T)
    gram = delta @ response
    require(finite(gram), "invalid contrast matrix")
    energy, basis = torch.linalg.eigh((gram + gram.T) * 0.5)
    keep = (energy > energy[-1] * relative).nonzero().flatten().flip(0)
    require(finite(energy) and len(keep) > 0 and energy[-1] > 0, "no independent contrast")
    k = min(d, len(keep), rank or g)
    keep = keep[:k]
    values = energy[keep]
    weight = (basis[:, keep].T @ response.T) / values.sqrt()[:, None]
    signal = delta @ weight.T
    noise = stats @ weight.T
    one = torch.eye(k, dtype=weight.dtype, device=weight.device)
    e1 = (noise.T @ noise + ridge * (weight @ weight.T) - one).abs().max()
    z = signal / values.sqrt()
    e2 = (z.T @ z - one).abs().max()
    require(
        float(max(e1, e2)) <= 3.0e-6 and finite(weight) and finite(e1) and finite(e2),
        "inaccurate contrast statistics, raise ridge or relative",
    )
    return Invariants(
        weight.contiguous(),
        values,
        ids,
        count,
        dict(
            pairs=n,
            groups=g,
            components=k,
            ridge=float(ridge),
            estimate=need,
            metric_error=float(e1),
            signal_error=float(e2),
            solver=solve.describe(),
        ),
    )
