"""Compact endpoint scores and search a concave hidden-state gap on a grid.

For a minimum, an affine row that is strictly above the same other row
at both endpoints cannot win in between. Reverse the test for a maximum.
Keep near ties for numerical caution. Retain both sets for additive
shifts. The reduced support can be reused for many grids and intervals.
Verify against the full reader before applying a selected weight.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from .blend_bound import Path
from .object_store import require


def _survive(lines, sign):
    # Carry slack beyond the rounding of the two affine operations.
    start = lines[0] * sign
    end = (lines[0] + lines[1]) * sign
    error = 64.0 * np.finfo(np.float64).eps * max(np.abs(lines).max(), np.finfo(np.float64).tiny)
    order = np.argsort(start, kind="stable")
    best = np.minimum.accumulate(end[order])
    loc = np.searchsorted(start[order], start - error, side="left") - 1
    return (loc < 0) | (best[loc] >= end - error)


def _small(v, mode):
    keep = _survive(v, 1.0) if mode == "min" else _survive(v, -1.0)
    if mode == "both":
        keep |= _survive(v, 1.0)
    return np.ascontiguousarray(v[:, keep])


def _value(scores, edges, guard, t):
    lo = 0.0
    hi = 0.0
    last = len(edges) - 1
    for j in range(last):
        a = np.inf
        b = -np.inf
        for i in range(edges[j], edges[j + 1]):
            v = scores[0, i] + scores[1, i] * t
            if v < a:
                a = v
            if v > b:
                b = v
        if j == 0:
            lo = a
        elif j == 1:
            hi = b
        elif guard and j == last - 2:
            lo = min(lo, a)
        elif guard and j == last - 1:
            hi = max(hi, b)
        else:
            lo += a
            hi += b
    return lo - hi


@lru_cache(maxsize=1)
def _compile():
    try:
        from numba import njit
    except ImportError as err:
        raise ImportError("use engine='numpy' or install numba") from err
    measure = njit(fastmath=False)(_value)

    @njit(fastmath=False)
    def solve(scores, edges, guard, count, left, right):
        tested = 0
        while right - left > 3:
            middle = (left + right) // 2
            a = measure(scores, edges, guard, middle / count)
            b = measure(scores, edges, guard, (middle + 1) / count)
            tested += 2
            if b > a:
                left = middle + 1
            else:
                right = middle
        best = -np.inf
        row = -1
        for i in range(left, right + 1):
            v = measure(scores, edges, guard, i / count)
            tested += 1
            if v > best:
                best = v
                row = i
        return best, row, tested

    return solve


@dataclass(frozen=True)
class Choice:
    steps: int
    index: int
    gap: float
    evaluations: int
    cross_checked: bool

    @property
    def mixture(self):
        return self.index / self.steps


class Index:
    """Build from an existing blend_bound.Path. Do not mutate the source.

    Every trial uses the same floating endpoint scores and nuisance
    scaling. Storage reports the additional table only. The source
    remains available to verify the numerical optimum and its neighbors.
    """

    def __init__(self, path, *, trim=True, max_bytes=256 * 1024**2):
        require(
            isinstance(path, Path) and type(trim) is bool and type(max_bytes) is int,
            "need a blend path and a memory budget",
        )
        parts = [t[0] for t in path._classes] + list(path._parts)
        modes = ["min", "max"] + ["both"] * len(path._parts)
        self.guard = path._guard is not None
        if self.guard:
            parts.extend(t[0] for t in path._guard)
            modes += ["min", "max"]
        size = sum(v.shape[1] for v in parts)
        require(size * 160 + 2048 <= max_bytes, "insufficient index workspace")
        raw = [_small(v, k) for v, k in zip(parts, modes)] if trim else parts
        self.original = size
        self.retained = sum(e.shape[1] for e in raw)
        self._scores = np.ascontiguousarray(np.concatenate(raw, axis=1))
        self._edges = np.cumsum([0] + [e.shape[1] for e in raw], dtype=np.int64)
        self._scores.setflags(write=False)
        self._edges.setflags(write=False)
        self._path = path

    @property
    def bytes(self):
        return self._scores.nbytes + self._edges.nbytes

    def _batch(self, t):
        # The NumPy path probes a uniform grid of 17 neighbors each
        # round. Keep one bracket on either side of its best sample.
        a = self._scores
        # Limit temporary workspace independent of the number of rows.
        low = np.zeros(len(t))
        high = low.copy()
        s = self._edges
        for j in range(len(s) - 1):
            start = s[j]
            end = s[j + 1]
            lo = np.full(len(t), np.inf)
            hi = -lo
            for k in range(start, end, 8192):
                table = a[:, k : min(k + 8192, end)]
                y = table[0] + t[:, None] * table[1]
                lo = np.minimum(lo, y.min(1))
                hi = np.maximum(hi, y.max(1))
            if j == 0:
                low = lo
            elif j == 1:
                high = hi
            elif self.guard and j == len(s) - 3:
                low = np.minimum(low, lo)
            elif self.guard and j == len(s) - 2:
                high = np.maximum(high, hi)
            else:
                low += lo
                high += hi
        return low - high

    def _search(self, count, first, last):
        visited = 0
        while True:
            step = max(1, (last - first) // 16)
            grid = np.arange(first, last + 1, step, dtype=np.int64)
            if grid[-1] != last:
                grid = np.append(grid, last)
            values = self._batch(grid / count)
            visited += len(grid)
            j = values.argmax()
            if step == 1:
                return float(values[j]), int(grid[j]), visited
            first = int(grid[max(0, j - 1)])
            last = int(grid[min(j + 1, len(grid) - 1)])

    def best(self, steps, *, first=0, last=None, engine="numpy", check=True):
        """Maximize on integer indices from first through last, inclusive.

        The underlying function is concave in exact real arithmetic.
        Near ties can move in finite precision. With check enabled,
        compare to the full untrimmed function and both neighbors.
        Non-concavity from saturation, quantizing a new state at each
        step or nonlinear activations requires a different search.
        """
        if last is None:
            last = steps
        require(
            all(type(v) is int for v in [first, last, steps])
            and 0 <= first <= last <= steps
            and 1 <= steps <= 2**40
            and engine in ("numpy", "numba")
            and type(check) is bool,
            "invalid blend interval or engine",
        )
        if engine == "numba":
            value, index, calls = _compile()(
                self._scores, self._edges, self.guard, steps, first, last
            )
        else:
            value, index, calls = self._search(steps, first, last)
        require(math.isfinite(value) and first <= index <= last, "bad grid result")
        if check:
            actual = self._path.at(index / steps).gap
            require(value == actual, "full and indexed scores disagree")
            for j in (index - 1, index + 1):
                if first <= j <= last:
                    require(self._path.at(j / steps).gap <= value, "failed neighbor check")
        return Choice(steps, index, value, calls, check)
