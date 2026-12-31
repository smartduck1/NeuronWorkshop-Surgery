"""Compiled single-coordinate search for indexed binary16 response factors.

Build once. Reuse with different target sets, sizes, priorities, and
radii. Rank exactly the same gains as needle.Finder on binary16 panels.
Each output row intersects a different set of sorted source prefixes.
Group guards into blocks with a rigorous magnitude test. The true rounded
step is still checked whenever the bound does not settle a block.

Numba is an optional accelerator. Index creation and JIT can exceed the
cost of a single query. Use Finder directly for small, one-off studies.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
from functools import lru_cache
import math
import numpy as np
from .object_store import require
from .needle import Choice, Finder


@dataclass(frozen=True)
class Ranking:
    choices: tuple[Choice, ...]
    certified: bool
    examined: int
    guarded: int
    scalar_checks: int
    block_checks: int


@lru_cache(maxsize=1)
def _kernel():
    from numba import njit

    @njit(fastmath=False)
    def choose(
        w,
        pa,
        pb,
        sa,
        sb,
        fa,
        fb,
        g,
        bins,
        chunk,
        lut,
        grid,
        ids,
        weights,
        order_a,
        order_b,
        radius,
        k,
        max_cells,
        transpose,
    ):
        # pa, pb hold observation sequences contiguous per feature. Only
        # nonzero aligned coordinates can produce a positive minimum gain.
        d, c = sa.shape[1], sb.shape[1]
        t = len(ids)
        gains = np.zeros(k, np.float64)
        rr = np.full(k, -1, np.int64)
        cc = np.full(k, -1, np.int64)
        val = np.zeros(k, np.float64)
        guard = np.full(k, -1, np.int64)
        weak = np.full(k, -1, np.int64)
        aa = np.empty(t, np.float64)
        peaks = np.empty(t, np.float64)
        calls = examined = guarded = blocks = 0
        for p in range(t):
            peaks[p] = abs(lut[sb[ids[p], order_b[p, 0]]])
        # Each column list is ordered by the magnitude in one target.
        # The first target also supplies an outer early exit.
        complete = True
        for row in range(d):
            i = order_a[row]
            f = lut[sa[ids[0], i]] * weights[0]
            if abs(f) * peaks[0] * radius < gains[-1] or f == 0.0:
                break
            pivot = 0
            length = c
            for p in range(t):
                q = ids[p]
                aa[p] = lut[sa[q, i]] * weights[p]
                size = abs(aa[p])
                if size == 0.0 or size * peaks[p] * radius < gains[-1]:
                    length = 0
                    break
                if gains[-1] > 0.0:
                    # With no positive incumbent a short prefix is unsafe.
                    # Use exactly the same product order as the objective.
                    bot, top = 0, length
                    while bot < top:
                        mid = (bot + top) // 2
                        if size * abs(lut[sb[q, order_b[p, mid]]]) * radius >= gains[-1]:
                            bot = mid + 1
                        else:
                            top = mid
                    if bot < length:
                        pivot = p
                        length = bot
            if length == 0:
                continue
            for at in range(length):
                j = order_b[pivot, at]
                h = aa[pivot] * lut[sb[ids[pivot], j]]
                if h == 0.0 or abs(h) * radius < gains[-1]:
                    break
                if examined >= max_cells:
                    complete = False
                    break
                examined += 1
                step = 1.0 if h > 0.0 else -1.0
                best = np.inf
                limit = -1
                for p in range(t):
                    score = aa[p] * lut[sb[ids[p], j]] * step
                    if score < best:
                        best = score
                        limit = ids[p]
                    if best <= 0.0 or best * radius < gains[-1]:
                        break
                if best <= 0.0 or best * radius < gains[-1]:
                    continue
                guarded += 1
                cap = radius
                blocker = -1
                for b in range(len(bins)):
                    blocks += 1
                    # The factor of two provides slack for division rounding.
                    if fa[i, b] * fb[j, b] * (2.0 * radius) < bins[b]:
                        continue
                    for z in range(b * chunk, min(len(g), (b + 1) * chunk)):
                        calls += 1
                        response = -(lut[pa[i, z]] * lut[pb[j, z]]) * step
                        if response <= 0.0:
                            continue
                        rat = g[z] / response
                        if response * min(rat, radius) > g[z]:
                            rat = np.nextafter(rat, 0.0)
                        if rat < cap or rat == cap and blocker < 0:
                            cap = rat
                            blocker = z
                            if cap <= 0.0 or best * cap < gains[-1]:
                                break
                    if cap <= 0.0 or best * cap < gains[-1]:
                        break
                if cap <= 0.0 or best * cap < gains[-1]:
                    continue
                point = i if not transpose else j
                slot = j if not transpose else i
                old = lut[w[point, slot]] * step
                end = old + cap
                if end - old > cap:
                    end = np.nextafter(end, -np.inf)
                value = grid[np.searchsorted(grid, end, side="right") - 1]
                delta = value - old
                gain = best * delta
                if delta > cap:
                    raise ValueError("unsafe stored movement")
                if gain <= 0.0 or gain < gains[-1]:
                    continue
                pos = k
                while pos > 0:
                    z = pos - 1
                    if gains[z] > gain or (
                        gains[z] == gain and (rr[z] < point or (rr[z] == point and cc[z] < slot))
                    ):
                        break
                    if pos < k:
                        rr[pos] = rr[z]
                        cc[pos] = cc[z]
                        val[pos] = val[z]
                        gains[pos] = gains[z]
                        guard[pos] = guard[z]
                        weak[pos] = weak[z]
                    pos = z
                if pos < k:
                    rr[pos] = point
                    cc[pos] = slot
                    val[pos] = value * step
                    gains[pos] = gain
                    guard[pos] = blocker
                    weak[pos] = limit
            if not complete:
                break
        return rr, cc, val, gains, guard, weak, complete, examined, guarded, calls, blocks

    return choose


class Index:
    """Read-only coordinates. The small in-memory sort cache is single-user."""

    def __init__(self, finder, *, chunk=64, cache=128, radius_limit=None, max_bytes=512 * 1024**2):
        """Optionally bind a maximum query radius. Exclude a whole guard row
        only when even its largest derivative cannot bind at that radius.
        A query beyond the declared limit needs a new index.
        """
        require(
            isinstance(finder, Finder)
            and all(t.dtype == np.float16 for t in (finder._w, finder._a, finder._b))
            and all(type(v) is int and v > 0 for v in (chunk, cache, max_bytes)),
            "need half precision Finder and positive index controls",
        )
        n, d = finder._a.shape
        c = finder._b.shape[1]
        require(
            radius_limit is None
            or type(radius_limit) in (int, float)
            and 0.0 < radius_limit <= 1.0e60,
            "invalid index radius",
        )
        require(max_bytes >= 8 * (24 * n + 2 * (d + c)), "selection budget exceeded")
        self._limit = radius_limit
        self.finder = finder
        if radius_limit is None:
            active = np.arange(n)
        else:
            # Double precision maxima of stored half elements. Require
            # both strict inequalities to exclude a rounded endpoint tie.
            def high(x):
                # Finite positive IEEE half patterns are ordered as uint16.
                # Mask off sign bits in bounded row tiles.
                z = np.empty(len(x), dtype=np.uint16)
                block = min(192, max(1, max_bytes // (8 * x.shape[1])))
                for i in range(0, len(x), block):
                    h = x[i : i + block].view(np.uint16)
                    z[i : i + len(h)] = (h & 32767).max(1)
                return z.view("e").astype("d")

            peak = high(finder._a) * high(finder._b)
            with np.errstate(over="ignore"):
                ratio = np.divide(finder._g, peak, out=np.full_like(peak, np.inf), where=peak > 0.0)
            active = np.flatnonzero(
                (peak > 0.0) & ((peak * radius_limit >= finder._g) | (ratio <= radius_limit))
            )
        self._live = active
        self._slack = finder._g[active]
        self.guard_rows = len(active)
        chunk = min(max(1, len(active)), chunk)
        cache = min(n, cache)
        length = (len(active) + chunk - 1) // chunk
        cost = (
            (d + c) * (4 * len(active) + 8 * length + 4 * chunk + 8 * cache + 64)
            + 64 * n
            + 4 * 1024**2
        )
        require(max_bytes >= cost and n < 2**31 and max(d, c) < 2**31, "index budget exceeded")
        self._pa = finder._a[active].T.copy().view(np.uint16)
        self._pb = finder._b[active].T.copy().view(np.uint16)

        def bounds(x):
            f = np.empty((x.shape[1], length), dtype="d")
            for a in range(length):
                h = x[active[chunk * a : chunk * (a + 1)]].view(np.uint16)
                f[:, a] = (h & 32767).max(axis=0).view("e")
            return f

        self._fa = bounds(finder._a)
        self._fb = bounds(finder._b)
        self._bins = np.minimum.reduceat(self._slack, np.arange(0, len(active), chunk))
        self._lut = np.arange(65536, dtype=np.uint16).view("e").astype("d")
        self._grid = np.unique(self._lut[np.isfinite(self._lut)])
        self._chunk = chunk
        self._cache = OrderedDict()
        self._size = cache
        self.estimated_bytes = cost

    @property
    def radius_limit(self):
        return self._limit

    def _order(self, h):
        if h in self._cache:
            self._cache.move_to_end(h)
            return self._cache[h]
        if len(self._cache) >= self._size:
            self._cache.popitem(last=False)
        item = tuple(
            np.argsort(-np.abs(f[h].astype("f"))).astype(np.int32)
            for f in (self.finder._a, self.finder._b)
        )
        self._cache[h] = item
        return item

    def rank(
        self,
        targets,
        *,
        radius,
        importance=None,
        k=8,
        max_cells=2**22,
        max_bytes=256 * 1024**2,
        axis="output",
    ):
        f = self.finder
        require(
            self.radius_limit is None
            or type(radius) in (int, float)
            and radius <= self.radius_limit,
            "query outside indexed radius",
        )
        n, d = f._a.shape
        c = f._b.shape[1]
        require(
            isinstance(targets, (tuple, list))
            and 0 < len(targets) <= n
            and all(type(h) is int and 0 <= h < n for h in targets)
            and len(set(targets)) == len(targets)
            and type(radius) in (int, float)
            and 0.0 < radius <= 1.0e60
            and all(type(v) is int and v > 0 for v in (k, max_cells, max_bytes))
            and max_cells < 2**62,
            "invalid targets or search controls",
        )
        if importance is None:
            importance = [1.0] * len(targets)
        require(
            isinstance(importance, (list, tuple))
            and len(importance) == len(targets)
            and all(type(v) in (int, float) and 0.0 < v <= 1.0e60 for v in importance),
            "invalid target importance",
        )
        require(
            max_bytes >= 1024 * k + 32 * (d + c) * (len(targets) + 2), "ranking workspace exceeded"
        )
        require(axis in ("output", "source"), "unknown outer order")
        reverse = axis == "source"
        if reverse:
            require(
                all(math.frexp(v)[0] == 0.5 and v >= 1.0e-60 for v in importance),
                "transposed importance must preserve product order exactly",
            )
        orders = [self._order(z) for z in targets]
        idx = int(reverse)
        if len(targets) == 1:
            order = orders[0][1 - idx][None, :]
        else:
            order = np.stack([z[1 - idx] for z in orders])
        pa, pb, sa, sb, fa, fb = (
            (self._pb, self._pa, f._b, f._a, self._fb, self._fa)
            if reverse
            else (self._pa, self._pb, f._a, f._b, self._fa, self._fb)
        )
        info = _kernel()(
            f._w.view(np.uint16),
            pa,
            pb,
            sa.view(np.uint16),
            sb.view(np.uint16),
            fa,
            fb,
            self._slack,
            self._bins,
            self._chunk,
            self._lut,
            self._grid,
            np.array(targets, dtype=np.int64),
            np.array(importance, dtype="d"),
            orders[0][idx],
            order,
            float(radius),
            k,
            max_cells,
            reverse,
        )
        hits = []
        for row, col, value, gain, g, h in zip(*info[:6]):
            if gain > 0.0:
                hits.append(
                    Choice(
                        int(row),
                        int(col),
                        float(f._w[row, col]),
                        float(value),
                        float(gain),
                        -1 if g < 0 else int(self._live[g]),
                        int(h),
                    )
                )
        return Ranking(tuple(hits), *info[6:])
