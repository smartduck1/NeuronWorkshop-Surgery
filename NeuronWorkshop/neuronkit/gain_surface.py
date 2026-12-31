"""Search gain policies without scanning every signal at every setting.

Parameters are tangent, in decreasing order, and support, in increasing
order. For fixed input geometry the gain only increases in either index.
More specifically it is a clipped maximum of two independent signals.
The subset of settings with gain <= an upper bound is therefore a
prefix rectangle. Subtract the rectangle with gain < the lower bound.
Accumulate these signed rectangles on one axis using a sweep and an
integer range-add tree or a compact prefix table. No approximate pruning or
floating-point reduction of weights. Empty intervals can never score.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from .angular_mix import Pair, Band, _valid, _box
from .object_store import require


def _ends(p, r, incoming, lower, upper, minimum, maximum, t, f):
    n = len(p)
    w = np.zeros(2 * n, dtype=np.int64)
    h = np.zeros(2 * n, dtype=np.int64)
    for i in range(n):
        if lower[i] > upper[i]:
            continue
        for side in range(2):
            j = i + side * n
            level = lower[i] if side else upper[i]
            if not incoming[i]:
                if minimum < level or (side == 0 and minimum == level):
                    w[j] = len(t)
                    h[j] = len(f)
                continue
            # Use the literal divisions and subtraction. Reversing these
            # floating operations at a tie may shift the strict cutoff.
            a = 0
            b = len(t)
            while a < b:
                k = (a + b) // 2
                v = min(maximum, max(minimum, max(r[i] / t[k], f[0]) - p[i]))
                if v < level or (side == 0 and v == level):
                    a = k + 1
                else:
                    b = k
            if a == 0:
                continue
            w[j] = a
            a = 0
            b = len(f)
            while a < b:
                k = (a + b) // 2
                v = min(maximum, max(minimum, max(r[i] / t[0], f[k]) - p[i]))
                if v < level or (side == 0 and v == level):
                    a = k + 1
                else:
                    b = k
            h[j] = a
    return w, h


def _sweep(w, h, points, order, nx, ny):
    size = 1
    while size < ny:
        size *= 2
    tree = np.zeros(2 * size, dtype=np.int64)
    tag = np.zeros(2 * size, dtype=np.int64)
    winner = np.zeros(2 * size, dtype=np.int64)
    for j in range(len(w)):
        if w[j] and h[j]:
            tree[size] += points[j]
            if h[j] < ny:
                tree[size + h[j]] -= points[j]
    val = 0
    for i in range(size):
        val += tree[size + i]
        tree[size + i] = val if i < ny else -(1 << 61)
        winner[size + i] = i
    for u in range(size - 1, 0, -1):
        l = u * 2
        q = l if tree[l] >= tree[l + 1] else l + 1
        tree[u] = tree[q]
        winner[u] = winner[q]
    best = tree[1]
    bx = 0
    by = winner[1]
    transitions = 0
    pos = 0
    while pos < len(w):
        at = w[order[pos]]
        if at == nx:
            break
        while pos < len(w) and w[order[pos]] == at:
            j = order[pos]
            pos += 1
            if at == 0 or h[j] == 0 or points[j] == 0:
                continue
            change = -points[j]
            if h[j] == size:
                tree[1] += change
                tag[1] += change
                continue
            # Update [0,h). On the path from h to the root the left
            # sibling of each right child is entirely inside this range.
            u = size + h[j]
            while u > 1:
                if u % 2:
                    tree[u - 1] += change
                    tag[u - 1] += change
                u //= 2
                l = u * 2
                q = l if tree[l] >= tree[l + 1] else l + 1
                tree[u] = tag[u] + tree[q]
                winner[u] = winner[q]
        if at > 0:
            transitions += 1
            if tree[1] > best:
                bx = at
                by = winner[1]
                best = tree[1]
    return bx, by, best, transitions


@lru_cache(maxsize=1)
def _kernels():
    try:
        from numba import njit
    except ImportError as exc:
        raise ImportError("Install numba or use compiled=False.") from exc
    return tuple(njit(fastmath=False)(f) for f in (_ends, _sweep))


def _table(w, h, points, nx, ny):
    table = np.zeros((nx + 1, ny + 1), dtype=np.int64)
    for i in range(len(w)):
        table[w[i], h[i]] += points[i]
    ix = iy = -1
    best = -1
    col = np.zeros(ny, dtype=np.int64)
    for i in range(nx - 1, -1, -1):
        run = 0
        for j in range(ny - 1, -1, -1):
            col[j] += table[i + 1, j + 1]
            run += col[j]
            if run >= best:
                best = run
                ix = i
                iy = j
    return ix, iy, best, nx


def _flat(w, h, points, nx, ny):
    table = np.zeros((nx + 1, ny + 1), dtype=np.int64)
    np.add.at(table, (w, h), points)
    rev = table[:0:-1, :0:-1]
    rev.cumsum(axis=1, out=rev)
    rev.cumsum(axis=0, out=rev)
    ix, iy = np.unravel_index(int(table[1:, 1:].argmax()), (nx, ny))
    return ix, iy, int(table[ix + 1, iy + 1]), nx


@lru_cache(maxsize=1)
def _dense():
    from numba import njit

    return njit(fastmath=False)(_table)


def _compact(w):
    axis, small = np.unique(np.asarray(w, dtype=np.int64), return_inverse=True)
    # Strip the inactive zero boundary. The representative of each range
    # is the first index in the cell, also when the last span is empty.
    positive = axis[axis > 0]
    starts = np.concatenate((np.zeros(1, dtype=np.int64), positive))
    return small + (1 if len(axis) and axis[0] > 0 else 0), starts


def _route(w, h, points, nx, ny, method, compiled, tree, free):
    bytes_per = 8 if compiled else 24
    side = (nx + 1) * (ny + 1)
    limit = min(free // bytes_per, max(1024, 32 * len(w)), 2**21)
    chosen = method

    def evaluate(a, b, c, d):
        require((c + 1) * (d + 1) * bytes_per <= free, "gain table exceeds budget")
        return (_dense() if compiled else _flat)(a, b, points, c, d)

    if chosen == "auto":
        chosen = "table" if side <= limit else "compact"
    if chosen == "table":
        return chosen, evaluate(w, h, nx, ny)
    if chosen == "compact":
        wx, xx = _compact(w)
        hy, yy = _compact(h)
        product = (len(xx) + 1) * (len(yy) + 1)
        if method == "compact" or product <= limit:
            i, j, v, events = evaluate(wx, hy, len(xx), len(yy))
            # Entries with start == axis length designate an open-ended
            # empty tail. Nonnegative weights and first-index ties prevent
            # an empty tail from winning over a real candidate.
            require(0 <= xx[i] < nx and 0 <= yy[j] < ny, "empty coordinate won")
            return chosen, (int(xx[i]), int(yy[j]), v, events)
    order = np.argsort(w, kind="stable")
    return "tree", tree(w, h, points, order, nx, ny)


@dataclass(frozen=True)
class Optimum:
    index: tuple[int, int]
    tangent: float
    support: float
    gain: torch.Tensor
    accepted: torch.Tensor
    report: dict

    def settings(self):
        """Arguments for a fresh coexist.Concordance. Recheck float32 delivery."""
        return dict(
            tangent=self.tangent,
            support=self.support,
            minimum=self.report["minimum"],
            maximum=self.report["maximum"],
        )


def _axis(t, down):
    require(
        _valid(t) and t.ndim == 1 and len(t) > 0 and t.min() > 0 and t.max() <= 1.0e6,
        "expected finite positive grid vectors",
    )
    if down:
        require(t.min() >= 1.0e-6 and bool((t[1:] < t[:-1]).all()), "use decreasing tangents")
    else:
        require(bool((t[1:] > t[:-1]).all()), "use increasing support")
    return _raw(t.double())


def _raw(z):
    return z.detach().resolve_conj().resolve_neg().contiguous().numpy()


@torch.no_grad()
def solve(
    pair,
    band,
    tangent,
    support,
    *,
    minimum=1.0,
    maximum=8.0,
    priority=None,
    protected=None,
    compiled=False,
    max_bytes=512 * 1024**2,
    method="auto",
):
    """Maximize protected rows first, then the total accepted integer weight.

    Choose 'table' for a bounded dense grid, 'compact' to deduplicate
    identical rows and columns, or 'tree' for a streaming range sweep.
    The default 'auto' uses a bounded table when the axes are small or
    compressible. The memory limit is checked before table allocation.
    Ties prefer the lower grid index in row-major order. Supplying a
    protected set does not guarantee feasibility. Inspect 'breaches'.
    The returned result optimizes only the given double-precision bands,
    not the task. Calibration and independent full replays remain essential.
    """
    _box(minimum, maximum)
    require(method in ("tree", "table", "compact", "auto"), "unknown gain method")
    require(
        isinstance(pair, Pair)
        and isinstance(band, Band)
        and type(compiled) is bool
        and all(isinstance(t, torch.Tensor) and t.ndim == 1 for t in (pair.p, tangent, support))
        and type(max_bytes) is int
        and max_bytes >= 384 * len(pair.p) + 24 * len(tangent) + 160 * len(support) + 4096,
        "invalid schedule or budget",
    )
    pair.validate()
    n = len(pair.p)
    require(
        all(_valid(t) and t.shape == (n,) for t in (band.lower, band.upper)), "missing gain bands"
    )
    tx = _axis(tangent, True)
    fy = _axis(support, False)
    weight = torch.ones(n, dtype=torch.long) if priority is None else priority
    hard = torch.zeros(n, dtype=torch.bool) if protected is None else protected
    require(
        all(
            isinstance(v, torch.Tensor)
            and v.device.type == "cpu"
            and v.layout == torch.strided
            and v.shape == (n,)
            for v in (weight, hard)
        )
        and weight.dtype == torch.long
        and hard.dtype == torch.bool
        and int(weight.min()) >= 0
        and int(weight.max()) * n < (1 << 56),
        "invalid priorities",
    )
    step = int(weight.sum()) + 1
    require(step * (int(hard.sum()) + 1) < (1 << 57), "priority range too wide")
    score = weight + hard.long() * step
    points = torch.cat([score, -score])
    compute, search = _kernels() if compiled else (_ends, _sweep)
    w, h = compute(
        _raw(pair.p),
        _raw(pair.r),
        _raw(pair.incoming),
        _raw(band.lower.double()),
        _raw(band.upper.double()),
        float(minimum),
        float(maximum),
        tx,
        fy,
    )
    free = max_bytes - 384 * n - 24 * len(tx) - 160 * len(fy) - 4096
    chosen, selection = _route(w, h, _raw(points), len(tx), len(fy), method, compiled, search, free)
    x, y, val, events = map(int, selection)
    a, b = float(tx[x]), float(fy[y])
    rate = pair.gain(a, b, minimum=minimum, maximum=maximum)
    hit = band.accepts(rate)
    require(int(score[hit].sum()) == val, "ordered search and independent rescore disagree")
    report = dict(
        cases=n,
        method=chosen,
        choices=len(tx) * len(fy),
        accepted=int(hit.sum()),
        blocked=int(band.blocked().sum()),
        breaches=int((hard & ~hit).sum()),
        protected=int(hard.sum()),
        credit=int(weight[hit].sum()),
        score=val,
        minimum=float(minimum),
        maximum=float(maximum),
        rectangles=int(np.count_nonzero((w > 0) & (h > 0))),
        sweep_positions=events + 1,
        maxima=int((rate == maximum).sum()),
    )
    return Optimum((x, y), a, b, rate, hit, report)
