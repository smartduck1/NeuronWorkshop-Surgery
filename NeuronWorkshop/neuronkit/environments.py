"""Separate two families under a product of measured nuisance changes.

For example, x contains text-sensitive states and one environment table
contains within-phrase differences from changing the photograph. Treat
each table as an independent choice of additive displacement. Include a
zero row in each table to cover the unchanged states. For a fixed linear
reader the extremum over this product (and its convex hull) decomposes
exactly. Hardware rounding and nonlinear changes in the real model still
require verification. The product is a stress model, never extra data.

The iterative solver supplies a direction and explicit convex mixtures
of exposed cases. The former bounds the largest gap from below after
storage conversion. The latter bounds it from above. Both bounds are
numerical and checked separately. No access to labels at inference.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .object_store import require
from .polarity import _tighten
from .systems import finite


@dataclass(frozen=True)
class Exposure:
    """Worst values of each row direction. Columns trace first the observation, then each factor."""

    on: torch.Tensor
    off: torch.Tensor
    adjacent: torch.Tensor
    competing: torch.Tensor
    count: int

    @property
    def gap(self):
        return self.on - self.off


def _set(x, y, factors, max_bytes):
    require(
        isinstance(factors, (tuple, list))
        and 0 < len(factors) <= 64
        and type(max_bytes) is int
        and all(
            isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and v.ndim == 2
            and min(v.shape) > 0
            and v.device.type == "cpu"
            and v.size(1) == x.size(1)
            and finite(v)
            for v in [x, *factors]
        )
        and isinstance(y, torch.Tensor)
        and y.dtype == torch.bool
        and y.device.type == "cpu"
        and y.shape == (len(x),)
        and y.any()
        and (~y).any(),
        "invalid labelled examples or perturbations",
    )
    size = x.numel() + sum(v.numel() for v in factors)
    require(8 * (size + 16 * len(x)) <= max_bytes, "insufficient environment workspace")
    return (
        tuple(v.detach().double() for v in [x, *factors]),
        y.nonzero().flatten(),
        (~y).nonzero().flatten(),
    )


def _read(rows, pos, neg, w):
    z = rows[0] @ w.T
    on, p = z[pos].min(0)
    off, n = z[neg].max(0)
    lower = [pos[p]]
    upper = [neg[n]]
    for v in rows[1:]:
        h = v @ w.T
        lo, i = h.min(0)
        hi, j = h.max(0)
        on = on + lo
        off = off + hi
        lower.append(i)
        upper.append(j)
    require(finite(on) and finite(off) and finite(on - off), "projection overflow")
    return on, off, torch.stack(lower, 1), torch.stack(upper, 1)


@torch.no_grad()
def expose(x, y, factors, directions, *, max_bytes=512 * 1024**2):
    """Check many directions on CPU. Returns min positives and max negatives.

    Cost scales with the sum of the numbers of alternatives. Count is
    the size of the Cartesian product including the number of examples.
    It counts formal assignments and need not equal unique states.
    """
    rows, pos, neg = _set(x, y, factors, max_bytes)
    require(
        isinstance(directions, torch.Tensor)
        and directions.is_floating_point()
        and directions.device.type == "cpu"
        and directions.ndim == 2
        and len(directions)
        and directions.size(1) == x.size(1)
        and finite(directions),
        "bad candidate directions",
    )
    fixed = 8 * (
        sum(v.numel() for v in rows) + 16 * len(x) + len(directions) * (12 * len(rows) + 8)
    )
    step = 8 * (3 * max(len(v) for v in rows) + x.size(1) + 8)
    tile = (max_bytes - fixed) // step
    require(tile > 0, "insufficient score workspace")
    results = [_read(rows, pos, neg, b.double()) for b in directions.split(tile)]
    return Exposure(*(torch.cat(t) for t in zip(*results)), math.prod(map(len, rows)))


def _states(rows, indices):
    z = rows[0][indices[:, 0]]
    for j, v in enumerate(rows[1:], 1):
        z += v[indices[:, j]]
    require(finite(z), "activation sum overflow")
    return z


@dataclass(frozen=True)
class Estimate:
    direction: torch.Tensor
    lower: float
    upper: float
    on: float
    off: float
    cases: torch.Tensor
    mass: torch.Tensor
    history: tuple

    def record(self):
        return dict(
            lower=self.lower,
            upper=self.upper,
            positive=self.on,
            negative=self.off,
            cases=len(self.cases),
            iterations=len(self.history),
            trace=self.history,
        )


def _lower(rows, pos, neg, w):
    on, off, _, _ = _read(rows, pos, neg, w.double()[None])
    gap = float((on - off) / w.double().norm().clamp_min(1.0))
    return max(0.0, gap), float(on), float(off)


def _signed_distance(rows, cases, mass, labels):
    u = _states(rows, cases)
    sign = labels[cases[:, 0]]
    a = mass.double()
    require(
        (a[sign] >= 0.0).all()
        and (a[~sign] <= 0.0).all()
        and abs(float(a[sign].sum()) - 1.0) < 1.0e-8
        and abs(float(a[~sign].sum()) + 1.0) < 1.0e-8,
        "invalid mixture weights",
    )
    m = a.clamp_min(0.0) / a[sign].sum() + a.clamp_max(0.0) / (-a[~sign].sum())
    return float((u.T @ m).norm())


@torch.no_grad()
def verify(x, y, factors, result, *, max_bytes=512 * 1024**2):
    """Recreate both bounds on original inputs. No trust in the optimization trace."""
    rows, pos, neg = _set(x, y, factors, max_bytes)
    require(isinstance(result, Estimate), "missing estimate")
    q, ids, m = result.direction, result.cases, result.mass
    require(
        all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in (q, ids, m))
        and ids.dtype == torch.long
        and ids.ndim == 2
        and ids.size(1) == len(rows)
        and len(ids) >= 2
        and q.shape == (x.size(1),)
        and q.is_floating_point()
        and finite(q)
        and m.is_floating_point()
        and m.shape == (len(ids),)
        and finite(m)
        and 8
        * (sum(v.numel() + 16 * len(v) for v in rows) + 4 * len(ids) * (x.size(1) + len(rows)))
        <= max_bytes,
        "incompatible witness or budget",
    )
    require(
        (ids >= 0).all() and all(int(ids[:, i].max()) < len(v) for i, v in enumerate(rows)),
        "invalid partner",
    )
    low, on, off = _lower(rows, pos, neg, q)
    high = _signed_distance(rows, ids, m, y)
    require(
        all(
            math.isfinite(a) and math.isclose(a, b, rel_tol=1.0e-8, abs_tol=1.0e-9)
            for a, b in zip(
                (low, high, on, off), (result.lower, result.upper, result.on, result.off)
            )
        )
        and low <= high + 1.0e-8 * max(1.0, high),
        "inconsistent separation",
    )
    return True


def _extreme(rows, pos, neg, direction, add):
    # Top alternatives differing in one factor around each worst
    # example. Guaranteed to include each exact extremum.
    z = [v @ direction for v in rows]
    result = []
    for ids, mult in ((pos, -1.0), (neg, 1.0)):
        ranks = [ids[(mult * z[0][ids]).topk(min(add, len(ids))).indices]]
        ranks.extend((mult * t).topk(min(add, len(t))).indices for t in z[1:])
        strongest = [int(t[0]) for t in ranks]
        result.append(tuple(strongest))
        for i, t in enumerate(ranks):
            for v in t[1:].tolist():
                chosen = strongest.copy()
                chosen[i] = v
                result.append(tuple(chosen))
    return result


@torch.no_grad()
def fit(
    x,
    y,
    factors,
    *,
    rounds=24,
    add=3,
    steps=600,
    tolerance=1.0e-5,
    engine="torch",
    storage=torch.float32,
    max_bytes=512 * 1024**2,
):
    """Optimize a linear direction under independent additive shifts.

    engine='numba' compiles the same pair exchange used by polarity.
    Distinct rows can select different shifts. Never assume such an
    envelope represents the hidden states of an unseen host edit.
    """
    require(
        engine in ("torch", "numba")
        and type(tolerance) in (float, int)
        and math.isfinite(tolerance)
        and 0.0 < tolerance < 1.0
        and all(type(v) is int and 1 <= v <= 100000 for v in (rounds, add, steps))
        and storage in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "invalid product search",
    )
    rows, pos, neg = _set(x, y, factors, max_bytes)
    count = math.prod(map(len, rows))
    cap = min(count, 2 + rounds * 2 * (1 + len(rows) * (add - 1)))
    size = 8 * (
        sum(v.numel() + 16 * len(v) for v in rows)
        + 6 * cap * x.size(1)
        + 4 * cap**2
        + 32 * cap * (len(rows) + 2)
    )
    require(max_bytes >= size, "search exceeds allocated work budget")
    if engine == "numba":
        from .polarity_cpu import tighten
    else:
        tighten = _tighten
    registry = dict.fromkeys([(int(i),) + (0,) * (len(rows) - 1) for i in (pos[0], neg[0])])
    mass = torch.ones(2, dtype=torch.float64)
    best = -1.0
    upper = math.inf
    log = []
    for k in range(rounds):
        ids = torch.tensor(list(registry), dtype=torch.long)
        sign = y[ids[:, 0]]
        z = _states(rows, ids)
        z[~sign] *= -1.0
        gram = z @ z.T
        require(finite(gram), "unstable environment geometry")
        mass = tighten(gram, mass, sign, steps, max(1.0e-20, 0.01 * tolerance**2))
        mass[sign] /= mass[sign].sum()
        mass[~sign] /= mass[~sign].sum()
        require(finite(mass) and (mass >= 0.0).all(), "invalid active support")
        point = z.T @ mass
        length = float(point.norm())
        require(math.isfinite(length), "invalid hull gap")
        w = (point / max(length, 1.0e-20)).to(storage)
        low, on, off = _lower(rows, pos, neg, w)
        if low > best:
            best, a, b, q = low, on, off, w
        if length < upper:
            active = mass > 0.0
            witness = ids[active].clone()
            support = (mass * torch.where(sign, 1.0, -1.0))[active]
            upper = length
        log.append((len(ids), best, upper))
        if upper - best <= tolerance or k + 1 == rounds:
            break
        registry.update(dict.fromkeys(_extreme(rows, pos, neg, point, add)))
        mass = torch.cat([mass, mass.new_zeros(len(registry) - len(mass))])
    limit = _signed_distance(rows, witness, support, y)
    require(best <= limit + 1.0e-8 * max(1.0, limit), "contradictory envelope")
    return Estimate(q, best, limit, a, b, witness, support, tuple(log))
