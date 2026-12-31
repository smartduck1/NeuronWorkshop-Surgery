"""Compile a continuous range of exact single-coordinate searches.

Every target weight is positive and bounded, as is the allowed radius.
A candidate's gain is monotone in every setting. First find the kth best
gain at the smallest settings. No cell whose upper corner falls strictly
below that lower guarantee can ever rank in this box. Keep *all* remaining
cells including ties. A new query still computes each actual binary16
value, binding guard and weakest target. No cached answers are returned.

This certifies a linear prediction over the supplied fixed factors. Changes
to the host, guards, competitors or targets require a new snapshot.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .needle import Choice
from .needle_index import Index
from .object_store import require


@lru_cache(maxsize=1)
def _build():
    from numba import njit

    @njit(fastmath=False)
    def build(
        a,
        b,
        w,
        pa,
        pb,
        g,
        actual,
        lut,
        grid,
        ids,
        priority,
        order_a,
        order_b,
        top,
        lower,
        budget,
        work,
    ):
        # Visit source coordinates in the first target's magnitude order.
        surviving = np.empty((budget, 2), np.int64)
        floors = np.empty((budget, 4), np.float64)
        held = np.empty((budget, 2), np.int64)
        ca = np.empty((budget, len(ids)), np.float64)
        cb = np.empty_like(ca)
        size = checked = aligned = 0
        for at in range(len(order_a)):
            j = order_a[at]
            y = lut[b[ids[0], j]]
            if abs(lut[a[ids[0], order_b[0, 0]]] * priority[0] * y) * top < lower or y == 0.0:
                break
            length = order_b.shape[1]
            pivot = 0
            for t in range(len(ids)):
                # Intersect sorted target prefixes. Any candidate must
                # meet this threshold in every target, so it is enough
                # to enumerate the shortest prefix and test all slopes.
                z = ids[t]
                v = abs(lut[b[z, j]])
                if v == 0.0 or abs(lut[a[z, order_b[t, 0]]] * priority[t]) * v * top < lower:
                    length = 0
                    break
                lo, hi = 0, length
                while lo < hi:
                    mid = (hi + lo) // 2
                    u = abs(lut[a[z, order_b[t, mid]]] * priority[t])
                    if u == 0.0 or u * v * top < lower:
                        hi = mid
                    else:
                        lo = mid + 1
                if lo < length:
                    length = lo
                    pivot = t
            for index in range(length):
                i = order_b[pivot, index]
                first = lut[a[ids[0], i]] * priority[0] * y
                if abs(first) * top < lower or first == 0.0:
                    continue
                checked += 1
                if checked > work:
                    return (None, 0, 0, 0, 0)
                direction = 1.0 if first > 0.0 else -1.0
                slope = abs(first)
                for t in range(1, len(ids)):
                    z = ids[t]
                    u = lut[a[z, i]] * priority[t] * lut[b[z, j]] * direction
                    slope = min(slope, u)
                    if slope <= 0.0 or slope * top < lower:
                        break
                if slope <= 0.0 or slope * top < lower:
                    continue
                aligned += 1
                # Keep both division and tightened witnesses. At a query
                # equal to the predecessor of a rounded quotient the guard
                # label can differ even when the displacement is identical.
                raw = cap = np.inf
                raw_row = guard = -1
                for q in range(len(g)):
                    press = -(lut[pa[i, q]] * lut[pb[j, q]]) * direction
                    if press <= 0.0:
                        continue
                    bound = g[q] / press
                    if bound < raw:
                        raw = bound
                        raw_row = actual[q]
                    if press * min(bound, top) > g[q]:
                        bound = np.nextafter(bound, 0.0)
                    if bound < cap:
                        cap = bound
                        guard = actual[q]
                    if cap == 0.0 or cap * slope < lower:
                        break
                if cap == 0.0 or cap * slope < lower:
                    continue
                old = lut[w[i, j]] * direction
                step = min(top, cap)
                endpoint = old + step
                if endpoint - old > step:
                    endpoint = np.nextafter(endpoint, -np.inf)
                stored = grid[np.searchsorted(grid, endpoint, side="right") - 1]
                if stored <= old or (stored - old) * slope < lower:
                    continue
                if size == budget:
                    return (None, 0, 0, 0, 0)
                surviving[size, 0] = i
                surviving[size, 1] = j
                floors[size, 0] = direction
                floors[size, 1] = old
                floors[size, 2] = raw
                floors[size, 3] = cap
                held[size, 0] = raw_row
                held[size, 1] = guard
                for t in range(len(ids)):
                    ca[size, t] = lut[a[ids[t], i]]
                    cb[size, t] = lut[b[ids[t], j]] * direction
                size += 1
        data = (
            surviving[:size].copy(),
            floors[:size].copy(),
            held[:size].copy(),
            ca[:size].copy(),
            cb[:size].copy(),
        )
        return data, size, checked, aligned, 1

    return build


@lru_cache(maxsize=1)
def _query():
    from numba import njit

    @njit(fastmath=False)
    def search(coords, limits, bind, a, b, grid, ids, scales, step, k):
        gains = np.zeros(k, np.float64)
        hit = np.full(k, -1, np.int64)
        weak = np.full(k, -1, np.int64)
        fence = np.full(k, -1, np.int64)
        new = np.zeros(k, np.float64)
        for h in range(len(coords)):
            old = limits[h, 1]
            cap = limits[h, 3]
            radius = min(step, cap)
            val = np.inf
            term = -1
            for t in range(len(ids)):
                score = a[h, t] * scales[t] * b[h, t]
                if score < val:
                    val = score
                    term = ids[t]
                    if val * radius < gains[-1]:
                        break
            if val * radius < gains[-1]:
                continue
            end = old + radius
            if end - old > radius:
                end = np.nextafter(end, -np.inf)
            x = grid[np.searchsorted(grid, end, side="right") - 1]
            if x - old > radius:
                raise ValueError("unsafe stored change")
            gain = val * (x - old)
            if gain <= 0.0 or gain < gains[-1]:
                continue
            i, j = coords[h, 0], coords[h, 1]
            p = k
            while p > 0:
                z = p - 1
                if gains[z] > gain:
                    break
                if gains[z] == gain:
                    prior = hit[z]
                    if coords[prior, 0] < i or (coords[prior, 0] == i and coords[prior, 1] < j):
                        break
                if p < k:
                    gains[p] = gains[z]
                    hit[p] = hit[z]
                    weak[p] = weak[z]
                    new[p] = new[z]
                    fence[p] = fence[z]
                p = z
            if p < k:
                gains[p] = gain
                weak[p] = term
                hit[p] = h
                new[p] = x * limits[h, 0]
                fence[p] = (
                    bind[h, 1]
                    if cap < step
                    else (bind[h, 0] if cap == step and limits[h, 2] == step else -1)
                )
        return hit, gains, weak, new, fence

    return search


def _interval(z):
    return (
        isinstance(z, (list, tuple))
        and len(z) == 2
        and all(type(x) in (int, float) for x in z)
        and (1.0e-60 <= z[0] <= z[1] <= 1.0e60)
    )


@dataclass(frozen=True)
class Window:
    radius: tuple
    priorities: tuple
    targets: tuple
    k: int
    floor: float
    examined: int
    eligible: int
    retained: int
    bytes: int
    _arrays: tuple
    _grid: np.ndarray
    _ids: np.ndarray

    def rank(self, radius, importance=None):
        if importance is None:
            importance = [1.0] * len(self.targets)
        require(
            type(radius) in (int, float)
            and self.radius[0] <= radius <= self.radius[1]
            and isinstance(importance, (list, tuple))
            and len(importance) == len(self.targets)
            and all(
                type(w) in (int, float) and a <= w <= b
                for w, (a, b) in zip(importance, self.priorities)
            ),
            "query outside the compiled search window",
        )
        ix, gain, weak, value, guard = _query()(
            *self._arrays,
            self._grid,
            self._ids,
            np.asarray(importance, dtype="d"),
            float(radius),
            self.k,
        )
        hits = []
        coords, params = self._arrays[:2]
        for z, h in enumerate(ix):
            if h < 0:
                break
            hits.append(
                Choice(
                    int(coords[h, 0]),
                    int(coords[h, 1]),
                    float(params[h, 1] * params[h, 0]),
                    float(value[z]),
                    float(gain[z]),
                    int(guard[z]),
                    int(weak[z]),
                )
            )
        return tuple(hits)


def compile_window(
    index,
    targets,
    radius,
    *,
    priorities=None,
    k=8,
    max_cells=2**23,
    max_keep=65536,
    max_bytes=256 * 1024**2,
):
    """Compile for a closed interval of radii and one interval per target.

    If the work or retained-cell budget runs out, no window is produced.
    Use narrower intervals or the single-query search instead. The byte
    estimate covers temporary arrays and the resulting data, excluding
    the pre-existing Index, interpreter and JIT.
    """
    require(
        isinstance(index, Index)
        and _interval(radius)
        and (index.radius_limit is None or radius[1] <= index.radius_limit)
        and isinstance(targets, (list, tuple))
        and 0 < len(targets) <= len(index.finder._a)
        and all(type(v) is int and v > 0 for v in (k, max_cells, max_keep, max_bytes))
        and max_cells < 2**62,
        "invalid window settings",
    )
    if priorities is None:
        priorities = [(1.0, 1.0)] * len(targets)
    require(
        isinstance(priorities, (list, tuple))
        and len(priorities) == len(targets)
        and all(_interval(z) for z in priorities),
        "invalid priority ranges",
    )
    f = index.finder
    reserve = min(max_keep, f._w.size)
    require(
        2 * reserve * (64 + 16 * len(targets))
        + 1024 * k
        + (128 + 12 * sum(f._w.shape)) * len(targets)
        + 1024**2
        <= max_bytes,
        "window exceeds workspace budget",
    )
    start = index.rank(
        targets,
        radius=radius[0],
        importance=[q[0] for q in priorities],
        k=k,
        max_cells=max_cells,
        max_bytes=max_bytes,
    )
    require(start.certified, "unable to certify the lower corner")
    floor = start.choices[-1].gain if len(start.choices) == k else 0.0
    right = index._order(targets[0])[1]
    left = np.stack([index._order(h)[0] for h in targets])
    ids = np.array(targets, dtype=np.int64)
    data, n, checked, aligned, ok = _build()(
        f._a.view(np.uint16),
        f._b.view(np.uint16),
        f._w.view(np.uint16),
        index._pa,
        index._pb,
        index._slack,
        index._live,
        index._lut,
        index._grid,
        ids,
        np.asarray([q[1] for q in priorities], dtype="d"),
        right,
        left,
        float(radius[1]),
        floor,
        reserve,
        max_cells,
    )
    require(ok and data is not None, "lower floor too weak for this window budget")
    grid = index._grid.copy()
    for z in (*data, ids, grid):
        z.setflags(write=False)
    size = sum(v.nbytes for v in (*data, grid, ids))
    obj = Window(
        tuple(radius),
        tuple(tuple(z) for z in priorities),
        tuple(targets),
        k,
        floor,
        checked,
        aligned,
        n,
        size,
        data,
        grid,
        ids,
    )
    require(
        obj.rank(radius[0], [z[0] for z in priorities]) == start.choices,
        "window self-check failed at lower corner",
    )
    return obj
