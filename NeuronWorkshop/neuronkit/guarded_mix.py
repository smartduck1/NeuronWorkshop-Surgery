"""Jointly place several tested one-weight changes at representable strengths.

Assume a frozen additive score model over independent stored coordinates.
Use the lower of a derivative and a measured one-edit secant, optionally
subtracting a disagreement penalty. This is an engineering estimate.
The solver certifies only its *finite prediction problem*. Interactions
and nonlinear effects require new host measurements after applying the
combined patch, across all layouts and on untouched examples.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import torch
from .object_store import require
from .systems import finite


def _ok(v, shape=None):
    return (
        isinstance(v, torch.Tensor)
        and v.is_floating_point()
        and (shape is None or tuple(v.shape) == tuple(shape))
        and v.device.type == "cpu"
        and finite(v)
    )


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _sequential(x, a, y):
    scores = x.copy()
    for j, t in enumerate(y):
        scores += a[:, j] * t
    return scores


def _bounds(base, lines):
    lo = base.copy()
    hi = base.copy()
    for a in lines.T:
        lo += np.minimum(a, 0.0)
        hi += np.maximum(a, 0.0)
    return lo, hi


def _strengths(before, after, intervals):
    # Include unmodified and fully modified endpoints. Compute every
    # actual coefficient from the rounded value in original precision.
    start = before.detach().double()
    delta = after.detach().double() - start
    grid = torch.linspace(0.0, 1.0, intervals + 1, dtype=torch.float64)
    vals = (start[:, None] + delta[:, None] * grid).to(before)
    vals[:, 0] = before
    vals[:, -1] = after
    require(finite(vals), "invalid storage grid")
    strength = (vals.double() - start[:, None]) / delta[:, None]
    require(
        finite(strength)
        and bool((strength.diff(dim=1) >= 0.0).all())
        and bool((strength[:, 0] == 0.0).all() and (strength[:, -1] == 1.0).all()),
        "nonmonotone storage grid",
    )
    return vals, strength.numpy()


@dataclass(frozen=True)
class Table:
    origin: torch.Tensor
    changes: torch.Tensor
    lower: torch.Tensor
    active: torch.Tensor
    coordinates: torch.Tensor
    schedules: int
    cases: int

    def evaluate(self, levels):
        """Recompute an indexed mixture on *all* case and layout rows."""
        require(
            isinstance(levels, torch.Tensor)
            and levels.dtype == torch.long
            and levels.device.type == "cpu"
            and levels.shape == (len(self.coordinates),)
            and bool(((levels >= 0) & (levels < self.coordinates.shape[1])).all()),
            "bad mixture index",
        )
        x = self.coordinates[torch.arange(len(levels)), levels]
        return torch.from_numpy(
            _sequential(self.origin.numpy(), self.changes.numpy(), x.numpy())
        ).reshape(self.schedules, self.cases)


@dataclass(frozen=True)
class Recipe:
    value: torch.Tensor
    selected: torch.Tensor
    strength: torch.Tensor
    score: torch.Tensor
    floor: float
    gap: float
    certified: bool
    nodes: int
    options: int
    rows: int
    retained: int
    method: str = "tree"


def _tree(base, slopes, limits, axis, budget):
    count = axis.shape[1]
    k = len(axis)
    # All independent coordinates, sorted by actual stored fraction.
    stack_depth = 3 + k * (int(math.ceil(math.log2(count))) + 1)
    left = np.zeros((stack_depth, k), np.int64)
    right = np.full((stack_depth, k), count - 1, np.int64)
    best = np.zeros(k, np.int64)
    gain = base.min()
    cost = 0.0
    size = 1
    visited = 0
    while size and visited < budget:
        size -= 1
        visited += 1
        low = left[size]
        high = right[size]
        upper = np.inf
        bind = 0
        reject = False
        for i in range(len(base)):
            v = base[i]
            for j in range(k):
                coeff = slopes[i, j]
                end = high[j] if coeff > 0.0 else low[j]
                v += coeff * axis[j, end]
            if v < limits[i] or v < gain:
                reject = True
                break
            if v < upper:
                bind = i
                upper = v
        if reject:
            continue
        lower_cost = 0.0
        coord = -1
        width = -1.0
        for j in range(k):
            z = axis[j, low[j]]
            lower_cost += z
            if high[j] <= low[j] or axis[j, high[j]] == z:
                continue
            span = abs(slopes[bind, j]) * (axis[j, high[j]] - z)
            if coord < 0 or span > width:
                coord = j
                width = span
        if upper == gain and lower_cost > cost:
            continue
        if coord < 0:
            earlier = False
            for j in range(k):
                if low[j] != best[j]:
                    earlier = low[j] < best[j]
                    break
            if upper > gain or lower_cost < cost or lower_cost == cost and earlier:
                gain = upper
                best = low.copy()
                cost = lower_cost
            continue
        # Push the child preferred by the binding objective last.
        shift = (high[coord] + low[coord]) // 2
        focus = 1 if slopes[bind, coord] > 0.0 else 0
        left[size + 1] = low
        right[size + 1] = high
        left[size + focus, coord] = shift + 1
        right[size + 1 - focus, coord] = shift
        size += 2
    return best, gain, visited, size


@lru_cache(maxsize=1)
def _compiled():
    from numba import njit

    return njit(fastmath=False)(_tree)


@torch.no_grad()
def design(
    original,
    final,
    base,
    prediction,
    measured,
    *,
    maximum_loss=0.1,
    penalty=0.5,
    intervals=64,
    max_bytes=512 * 1024**2,
):
    """Make the finite problem and discard provably inactive rows.

    Original and final are matching [edits] vectors of distinct scalar
    locations. Base is [schedules,cases] of positive leads. Prediction
    can be [edits,cases] or [schedules,edits,cases]. Measured is the
    observed absolute lead of each individual edit [schedules,edits,cases].
    Maximum loss is a fraction of the original margin, applied to each
    replay. Penalty is a nonnegative multiplier on the disagreement.
    """
    require(
        _ok(original)
        and original.ndim == 1
        and _ok(final, original.shape)
        and original.dtype == final.dtype
        and bool((original != final).all())
        and _ok(base)
        and base.ndim == 2
        and bool((base > 0.0).all())
        and type(intervals) is int
        and intervals > 0
        and _number(penalty)
        and penalty >= 0.0
        and _number(maximum_loss)
        and 0.0 <= maximum_loss <= 1.0,
        "invalid one-cell endpoints, margins or controls",
    )
    s, n = base.shape
    k = len(original)
    require(
        _ok(measured, (s, k, n))
        and _ok(prediction)
        and tuple(prediction.shape) in ((k, n), (s, k, n))
        and type(max_bytes) is int
        and max_bytes >= 8 * (s * n * (10 * k + 20) + 12 * k * (intervals + 1)),
        "incompatible measurements or budget exceeded",
    )
    b = base.detach().double()
    slope = prediction.detach().double()
    live = measured.detach().double() - b[:, None, :]
    effect = torch.minimum(slope, live) - penalty * (slope - live).abs()
    a = effect.transpose(1, 2).reshape(s * n, k).contiguous()
    require(finite(a), "nonfinite predicted effect")
    v, z = _strengths(original, final, intervals)
    b = b.flatten().clone()
    lower = b * (1.0 - maximum_loss)
    lo, hi = _bounds(b.numpy(), a.numpy())
    require(np.isfinite(lo).all() and np.isfinite(hi).all(), "nonfinite endpoint")
    # Retain every row which could bind the objective or violate a guard.
    use = torch.from_numpy((lo <= hi.min()) | (lo < lower.numpy()))
    return Table(b, a, lower, use, torch.from_numpy(z), s, n), v


def engine(method, compiled, k, m, n):
    """Pick one backend. The automatic policy is a heuristic, never a bound."""
    require(
        method in ("auto", "tree", "guided")
        and type(compiled) is bool
        and all(type(x) is int and x > 0 for x in (k, m, n)),
        "bad search method",
    )
    if method == "auto":
        method = "guided" if 2 <= k <= 12 and m >= 33 and n <= 256 else "tree"
    if method == "guided":
        from .mix_guide import guided, compile_guided

        return method, (compile_guided() if compiled else guided)
    return method, (_compiled() if compiled else _tree)


@torch.no_grad()
def solve(table, values, *, nodes=1000000, compiled=False, max_bytes=512 * 1024**2, method="auto"):
    """Certify the highest predicted worst lead, breaking ties by sum of
    fractions then lexicographic order. Treat a budget stop as provisional.

    Use method='tree' for the small interval tree or 'guided' for extra
    joint constraints with an independently checked upper bound. The latter
    needs IEEE binary64 with gradual underflow. The budget includes any
    initial discrete probes. Automatic selection is workload-dependent.
    """
    require(
        isinstance(table, Table)
        and type(compiled) is bool
        and type(nodes) is int
        and 0 < nodes < 2**62
        and _ok(values)
        and values.ndim == 2
        and values.size(1) > 1,
        "invalid table or search controls",
    )
    k, m = values.shape
    require(
        all(type(x) is int and x > 0 for x in (table.cases, table.schedules)),
        "invalid layout count",
    )
    n = table.cases * table.schedules
    require(
        type(max_bytes) is int
        and max_bytes >= 8 * (n * (4 * k + 24) + k * (12 * m + 8 * k * (m.bit_length() + 1) + 128))
        and _ok(table.coordinates, (k, m))
        and _ok(table.origin, (n,))
        and _ok(table.changes, (n, k))
        and _ok(table.lower, (n,))
        and all(
            z.dtype == torch.float64
            for z in (table.coordinates, table.origin, table.changes, table.lower)
        )
        and isinstance(table.active, torch.Tensor)
        and table.active.dtype == torch.bool
        and table.active.device.type == "cpu"
        and table.active.shape == (n,)
        and bool((table.origin >= table.lower).all()),
        "invalid constraints or working budget",
    )
    endpoints, check = _strengths(values[:, 0], values[:, -1], m - 1)
    require(
        torch.equal(endpoints, values) and np.array_equal(check, table.coordinates.numpy()),
        "grid no longer matches",
    )
    b, a, g = table.origin.numpy(), table.changes.numpy(), table.lower.numpy()
    lo, hi = _bounds(b, a)
    use = (lo <= hi.min()) | (lo < g)
    require(
        np.isfinite(lo).all()
        and np.isfinite(hi).all()
        and np.array_equal(use, table.active.numpy()),
        "changed constraint screening",
    )
    mode, dispatch = engine(method, compiled, k, m, int(use.sum()))
    if mode == "guided":
        require(
            float(np.multiply(np.finfo(float).tiny, 0.5)) > 0.0,
            "need gradual underflow for combined pruning",
        )
    idx, gain, visited, left = dispatch(b[use], a[use], g[use], check, nodes)
    ix = torch.from_numpy(idx)
    w = values[torch.arange(k), ix]
    ratios = table.coordinates[torch.arange(k), ix]
    score = table.evaluate(ix)
    gap = score.flatten() - table.lower
    require(
        finite(score) and float(score.min()) == gain and bool((gap >= 0.0).all()),
        "full-panel check differs from search",
    )
    return Recipe(
        w,
        ix,
        ratios,
        score,
        float(gain),
        float(gap.min()),
        left == 0,
        int(visited),
        m**k,
        n,
        int(use.sum()),
        mode,
    )
