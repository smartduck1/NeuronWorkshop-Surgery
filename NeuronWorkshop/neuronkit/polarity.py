"""Separate a hidden activity from its strongest counterexamples.

For a unit vector, the gap is the smallest projection of a positive
sample minus the largest projection of a negative sample. Its maximum
over the unit ball equals the distance between the two convex hulls.
The midpoint is an affine decision threshold. Compute the worst pair
without constructing the Cartesian product. Each visited positive and
negative point can participate independently in the dual combination.

The returned lower bound is remeasured after storing the direction. The
upper bound is the distance of two feasible mixtures. Bounds are numeric
diagnostics in float64, not directed-rounding certificates. An inconclusive
interval is not proof of impossibility.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from .object_store import require
from .systems import finite


def _data(x, mask, max_bytes):
    require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.device.type == "cpu"
        and x.is_floating_point()
        and isinstance(mask, torch.Tensor)
        and mask.dtype == torch.bool
        and mask.device == x.device
        and mask.shape == (len(x),)
        and mask.any()
        and (~mask).any()
        and type(max_bytes) is int,
        "need finite CPU states and a nonconstant Boolean role",
    )
    n, d = x.shape
    base = 8 * (n * d + 14 * n + 24 * d) + n * d
    require(base <= max_bytes and finite(x), "excessive or nonfinite states")
    return base


@dataclass(frozen=True)
class Gap:
    direction: torch.Tensor
    mass: torch.Tensor
    floor: float
    ceiling: float
    on: float
    off: float
    history: tuple

    def record(self):
        return dict(
            lower=self.floor,
            upper=self.ceiling,
            positive=self.on,
            negative=self.off,
            active=int((self.mass != 0).sum()),
            steps=len(self.history),
            trace=self.history,
        )


def _measure(x, t, w, m):
    q = w.double()
    r = q.norm().clamp_min(1.0)
    scores = x @ q
    on = scores[t].min()
    off = scores[~t].max()
    floor = ((on - off) / r).clamp_min(0.0)
    a = m.double()
    # Normalize each convex combination independently to limit drift.
    a = a.clamp_min(0.0) / a[t].sum() + a.clamp_max(0.0) / (-a[~t].sum())
    ceiling = (x.T @ a).norm()
    require(
        all(math.isfinite(float(v)) for v in (floor, ceiling, on, off))
        and floor <= ceiling + 1.0e-8 * max(1.0, float(ceiling)),
        "inconsistent separation witnesses",
    )
    return tuple(map(float, (floor, ceiling, on, off)))


@torch.no_grad()
def check(x, positive, result, *, max_bytes=1024**3):
    """Recompute both bounds on the original matrix. Reject corrupt witnesses."""
    _data(x, positive, max_bytes)
    require(isinstance(result, Gap), "missing result")
    w, m = result.direction, result.mass
    require(
        all(
            isinstance(v, torch.Tensor)
            and v.device.type == "cpu"
            and v.is_floating_point()
            and finite(v)
            for v in [w, m]
        )
        and w.shape == (x.size(1),)
        and m.shape == positive.shape
        and (m[positive] >= 0).all()
        and (m[~positive] <= 0).all()
        and abs(float(m[positive].sum()) - 1) < 1.0e-8
        and abs(float(m[~positive].sum()) + 1) < 1.0e-8,
        "bad polarity witnesses",
    )
    scores = _measure(x.double(), positive, w, m)
    require(
        all(
            math.isclose(a, b, rel_tol=1.0e-8, abs_tol=1.0e-8)
            for a, b in zip(
                scores, (result.floor, result.ceiling, result.on, result.off), strict=True
            )
        ),
        "stale separation",
    )
    return True


def _tighten(gram, mass, sign, steps, tol):
    """Pairwise coordinate descent on the two simplices of selected points."""
    g = gram @ mass
    groups = [torch.where(sign == s)[0] for s in (True, False)]
    for _ in range(steps):
        best = None
        for ids in groups:
            i = ids[g[ids].masked_fill(mass[ids] <= 0.0, -torch.inf).argmax()]
            j = ids[g[ids].argmin()]
            need = float(g[i] - g[j])
            if best is None or need > best[0]:
                best = need, i, j
        need, i, j = best
        if need <= tol:
            break
        denom = float(gram[i, i] + gram[j, j] - 2 * gram[i, j])
        delta = min(float(mass[i]), need / denom) if denom > 0 else float(mass[i])
        mass[i] -= delta
        mass[j] += delta
        g += delta * (gram[:, j] - gram[:, i])
    return mass


@torch.no_grad()
def separate(
    x,
    positive,
    *,
    rounds=20,
    add=6,
    steps=160,
    tolerance=1.0e-5,
    storage=torch.float32,
    max_bytes=1024**3,
    engine="torch",
):
    """Use a small working set. The returned mass is signed, one entry per row.

    engine="numba" compiles the iterative exchange loop on the first use.
    Amortize compilation across many fits. Both paths revisit the original
    matrix after quantization and report the same type of primal/dual bounds.
    """
    require(engine in ("torch", "numba"), "unknown polarity solver")
    if engine == "numba":
        from .polarity_cpu import tighten
    else:
        tighten = _tighten
    base = _data(x, positive, max_bytes)
    require(
        all(type(k) is int and 1 <= k <= 100000 for k in (rounds, add, steps))
        and type(tolerance) in (float, int)
        and math.isfinite(tolerance)
        and 0 < tolerance < 1
        and storage in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "bad separation settings",
    )
    limit = min(len(x), 2 + rounds * 2 * add)
    require(
        base + 8 * (4 * limit * x.size(1) + 3 * limit * limit + limit * 20) <= max_bytes,
        "separation exceeds budget",
    )
    data = x.double()
    mask = positive
    pos, neg = (torch.where(label)[0] for label in (mask, ~mask))
    ids = torch.tensor([pos[0], neg[0]], dtype=torch.long)
    m = torch.ones(2, dtype=torch.double)
    candidates = []
    best = -1.0
    report = []
    for it in range(rounds):
        z = data[ids]
        sign = mask[ids]
        z[~sign] *= -1.0
        gram = z @ z.T
        require(finite(gram), "excessive state magnitude")
        m = tighten(gram, m, sign, steps, max(1.0e-20, tolerance**2 * 0.01))
        m[sign] /= m[sign].sum()
        m[~sign] /= m[~sign].sum()
        point = z.T @ m
        norm = point.norm()
        full = data.new_zeros(len(x))
        full[ids] = m * sign.double().mul(2).sub(1)
        q = (point / norm.clamp_min(1.0e-18)).to(storage)
        y = data @ q.double()
        low = y[pos].min()
        high = y[neg].max()
        value = float((low - high) / q.double().norm().clamp_min(1.0))
        upper = float(norm)
        require(math.isfinite(value) and math.isfinite(upper), "nonfinite separation")
        if not candidates or value > best:
            best = value
            candidates = [q]
        report.append((len(ids), max(best, 0.0), upper))
        if upper - max(best, 0.0) <= tolerance or it + 1 == rounds:
            break
        # Select by unrounded projections so quantization does not stall
        # the upper bound. Never materialize pairwise differences.
        s = data @ point
        ext = torch.cat(
            (
                pos[torch.topk(-s[pos], min(add, len(pos))).indices],
                neg[torch.topk(s[neg], min(add, len(neg))).indices],
            )
        )
        new = ext[~torch.isin(ext, ids)]
        ids = torch.cat((ids, new))
        m = torch.cat((m, m.new_zeros(len(new))))
    w = candidates[0]
    bounds = _measure(data, mask, w, full)
    return Gap(w, full, *bounds, tuple(report))
