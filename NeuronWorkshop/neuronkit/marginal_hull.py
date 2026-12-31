"""Independent active sets for the environment product solver.

The convex hull of a sum of finite sets equals the sum of their convex
hulls. Optimize one simple probability distribution per arm and factor
instead of assigning mass to entire combinations. To verify with the
separate checker, convert the distributions to complete cases by a
shared quantile coupling. At most the sum of the support sizes is needed.
"""

from __future__ import annotations
import math
from functools import lru_cache
import torch
import numpy as np

from .environments import _set, _lower, _signed_distance, Estimate
from .object_store import require
from .systems import finite


def _exchange(gram, mass, group, num, steps, tol):
    d = gram @ mass
    ids = [torch.where(group == k)[0] for k in range(num)]
    for _ in range(steps):
        top = None
        for ii in ids:
            u = ii[d[ii].masked_fill(mass[ii] <= 0.0, -torch.inf).argmax()]
            v = ii[d[ii].argmin()]
            amount = float(d[u] - d[v])
            if top is None or amount > top[0]:
                top = (amount, u, v)
        amount, u, v = top
        if amount <= tol:
            break
        scale = float(gram[u, u] + gram[v, v] - 2.0 * gram[u, v])
        delta = float(mass[u])
        if scale > 0.0:
            delta = min(delta, amount / scale)
        mass[u] -= delta
        mass[v] += delta
        d += (gram[v] - gram[u]) * delta
    return mass


@lru_cache(maxsize=1)
def _solver():
    try:
        from numba import njit
    except ImportError as err:
        raise ImportError("choose engine='torch' or install numba") from err

    @njit(fastmath=False)
    def run(gram, mass, group, gradient, num, steps, tol):
        high = np.empty(num)
        low = np.empty(num)
        source = np.empty(num, dtype=np.int64)
        dest = np.empty(num, dtype=np.int64)
        for it in range(steps):
            high.fill(-np.inf)
            low.fill(np.inf)
            for i in range(len(mass)):
                t = group[i]
                if mass[i] > 0.0 and gradient[i] > high[t]:
                    high[t] = gradient[i]
                    source[t] = i
                if gradient[i] < low[t]:
                    low[t] = gradient[i]
                    dest[t] = i
            index = 0
            best = -np.inf
            for j in range(num):
                if not np.isfinite(high[j]):
                    raise ValueError("invalid arm support")
                gain = high[j] - low[j]
                if gain > best:
                    index = j
                    best = gain
            if best <= tol:
                break
            a = source[index]
            b = dest[index]
            delta = mass[a]
            norm = gram[a, a] + gram[b, b] - 2.0 * gram[a, b]
            if norm > 0.0:
                delta = min(delta, best / norm)
            mass[a] -= delta
            mass[b] += delta
            for i in range(len(mass)):
                gradient[i] += delta * (gram[b, i] - gram[a, i])

    return run


def _fast(gram, mass, group, num, steps, tol):
    d = gram @ mass
    _solver()(gram.numpy(), mass.numpy(), group.numpy(), d.numpy(), num, steps, tol)
    return mass


def _couple(group, picks, mass, k):
    # A cumulative interval belongs to the first sample reaching its
    # upper endpoint in each distribution. Quantiles at one are included.
    assignments = []
    coeff = []
    for side in (0, 1):
        tables = []
        rows = []
        for j in range(side, k, 2):
            use = (group == j) & (mass > 0.0)
            ids = picks[use]
            cdf = mass[use].cumsum(0)
            cdf = cdf / cdf[-1]
            tables.append(cdf)
            rows.append(ids)
        breaks = torch.cat(tables).unique(sorted=True)
        ids = torch.stack([ii[torch.searchsorted(t, breaks)] for ii, t in zip(rows, tables)], dim=1)
        delta = breaks.diff(prepend=breaks.new_zeros(1))
        assignments.append(ids)
        coeff.append(delta if not side else -delta)
    return torch.cat(assignments), torch.cat(coeff)


@torch.no_grad()
def fit(
    x,
    y,
    factors,
    *,
    rounds=24,
    add=4,
    steps=600,
    tolerance=1.0e-5,
    engine="torch",
    storage=torch.float32,
    max_bytes=512 * 1024**2,
):
    """Drop-in alternative for environments.fit. Use environments.verify.

    This method can grow a larger Gram matrix. The returned cases index
    actual rows and factors. Its lower bound is the measured separation
    and the upper bound is from an independently checkable mixture.
    """
    require(
        engine in ("torch", "numba")
        and type(tolerance) in (float, int)
        and math.isfinite(tolerance)
        and 0.0 < tolerance < 1.0
        and all(type(v) is int and 1 <= v <= 100000 for v in (rounds, add, steps))
        and storage in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "bad marginal search",
    )
    rows, pos, neg = _set(x, y, factors, max_bytes)
    k = 2 * len(rows)
    n, d = x.shape
    cap = min(n + 2 * sum(len(v) for v in factors), k * (1 + add * (rounds - 1)))
    size = 8 * (
        sum(t.numel() + 24 * len(t) for t in rows) + 8 * cap * d + 4 * cap**2 + 32 * cap * (k + 2)
    )
    require(size <= max_bytes, "active matrix exceeds budget")
    tighten = _exchange if engine == "torch" else _fast
    registry = dict.fromkeys(
        [(i, int(pos[0] if i == 0 else neg[0]) if i < 2 else 0) for i in range(k)]
    )
    mass = torch.ones(k, dtype=torch.float64)
    best = -1.0
    upper = math.inf
    info = []
    for r in range(rounds):
        raw = torch.tensor(list(registry), dtype=torch.long)
        group, idx = raw.T.contiguous()
        z = torch.empty(len(raw), d, dtype=torch.double)
        for j, t in enumerate(rows):
            take = group // 2 == j
            z[take] = t[idx[take]]
        z[group % 2 == 1] *= -1.0
        gram = z @ z.T
        require(finite(gram), "invalid marginal geometry")
        mass = tighten(gram, mass, group, k, steps, max(0.01 * tolerance**2, 1.0e-20))
        denom = mass.new_zeros(k).index_add_(0, group, mass)
        mass /= denom[group]
        require(finite(mass) and (mass >= 0.0).all(), "invalid arm mixture")
        point = z.T @ mass
        span = float(point.norm())
        require(math.isfinite(span), "hull overflow")
        w = (point / max(span, 1.0e-20)).to(storage)
        score, on, off = _lower(rows, pos, neg, w)
        if score > best:
            best, q, a, b = score, w, on, off
        if span < upper:
            upper = span
            witness = _couple(group, idx, mass, k)
        info.append((len(raw), best, upper))
        if upper - best <= tolerance or r + 1 == rounds:
            break
        for j, t in enumerate(rows):
            v = t @ point
            for side in (0, 1):
                block = (pos, neg)[side] if j == 0 else None
                scores = v if block is None else v[block]
                order = scores.topk(min(add, len(scores)), largest=bool(side)).indices
                if block is not None:
                    order = block[order]
                for index in order.tolist():
                    registry[(2 * j + side, index)] = None
        mass = torch.cat([mass, mass.new_zeros(len(registry) - len(mass))])
    cover, weights = witness
    limit = _signed_distance(rows, cover, weights, y)
    require(best <= limit + 1.0e-8 * max(1.0, limit), "inconsistent product bounds")
    return Estimate(q, best, limit, a, b, cover, weights, tuple(info))
