"""Continuous hints with outward-rounded infeasibility checks on finite grids.

The small floating simplex is *only* a supplier of nonnegative
multipliers and child ordering hints. No simplex status, pivot, reported
bound, floating minimizer or relaxation tolerance can remove an edit.
A box can be discarded by combining incompatible rows only after the
multiplier check proves an upper bound strictly below zero. The solver's
other pruning and all leaf comparisons use the same ordered products and
sums as Table.evaluate. Use round-to-nearest binary64 on CPU with gradual
underflow and no fast math.
"""

from __future__ import annotations
from functools import lru_cache
import math
import numpy as np


def _ceiling(base, slopes):
    # For q_j in [0,1], the ordered floating score is bounded above
    # by out_i + sum_j slopes_ij * q_j in *real* arithmetic.
    # Each multiplication errs by at most one ULP at abs(coefficient).
    # Bound the following addition by one ULP at its largest magnitude.
    out = base.copy()
    for i in range(len(base)):
        size = abs(base[i])
        for j in range(slopes.shape[1]):
            unit = abs(slopes[i, j])
            size = np.nextafter(size + unit, np.inf)
            ep = np.nextafter(unit, np.inf) - unit
            es = np.nextafter(size, np.inf) - size
            out[i] = np.nextafter(out[i] + ep, np.inf)
            out[i] = np.nextafter(out[i] + es, np.inf)
    return out


def _cut(offset, slopes, threshold, lo, hi, ids, prices):
    # If all rows can meet their threshold, then any nonnegative
    # weighted sum of (score - threshold) can reach at least zero.
    # Round every operation in the checking pass towards +infinity.
    # Even a nonsensical simplex solution gives a valid inequality.
    n, k = slopes.shape
    total = 0.0
    line = np.zeros(k)
    active = False
    for z in range(len(prices)):
        row = ids[z]
        v = prices[z]
        if not (0 <= row < n and np.isfinite(v) and v > 0.0):
            continue
        active = True
        term = np.nextafter(offset[row] - threshold[row], np.inf)
        prod = np.nextafter(v * term, np.inf)
        if not np.isfinite(prod):
            return False
        total = np.nextafter(total + prod, np.inf)
        if not np.isfinite(total):
            return False
        for j in range(k):
            p = np.nextafter(v * slopes[row, j], np.inf)
            if not np.isfinite(p):
                return False
            line[j] = np.nextafter(line[j] + p, np.inf)
            if not np.isfinite(line[j]):
                return False
    if not active:
        return False
    for j in range(k):
        q = hi[j] if line[j] > 0.0 else lo[j]
        prod = np.nextafter(q * line[j], np.inf)
        if not np.isfinite(prod):
            return False
        total = np.nextafter(total + prod, np.inf)
        if not np.isfinite(total):
            return False
    return total < 0.0


def _hint(base, slopes, threshold, lo, hi, scratch, basic, nonbasic, seed):
    # Maximize the minimum slack. Write y=lo+x and translate the slack
    # variable until x=0 is feasible. Use a compact simplex dictionary
    # of (n+k+1) by (k+2). Degenerate or ill-scaled pivots can simply
    # decline to help. No returned value is itself a pruning condition.
    n, k = slopes.shape
    rows = n + k
    cols = k + 1
    for j in range(cols):
        nonbasic[j] = j
    floor = np.inf
    for i in range(n):
        value = base[i] - threshold[i]
        for j in range(k):
            value += slopes[i, j] * lo[j]
            scratch[i, j] = -slopes[i, j]
        floor = min(floor, value)
        scratch[i, k] = 1.0
        scratch[i, cols] = value
        basic[i] = cols + i
    for i in range(n):
        scratch[i, cols] -= floor
    for j in range(k):
        ii = n + j
        basic[ii] = cols + ii
        for h in range(cols):
            scratch[ii, h] = 0.0
        scratch[ii, j] = 1.0
        scratch[ii, cols] = hi[j] - lo[j]
        seed[j] = lo[j]
    for h in range(cols + 1):
        scratch[rows, h] = 0.0
    scratch[rows, k] = -1.0
    for _ in range(8 * k + 16):
        column = -1
        improving = -1.0e-13
        for j in range(cols):
            val = scratch[rows, j]
            if val < improving:
                improving = val
                column = j
        if column < 0:
            break
        row = -1
        step = np.inf
        for i in range(rows):
            a = scratch[i, column]
            if a <= 1.0e-14:
                continue
            ratio = scratch[i, cols] / a
            if ratio < step:
                step = ratio
                row = i
        if row < 0 or not np.isfinite(step) or step < -1.0e-7:
            return False
        v = 1.0 / scratch[row, column]
        for j in range(cols + 1):
            scratch[row, j] *= v
        scratch[row, column] = v
        for i in range(rows + 1):
            if i == row:
                continue
            c = scratch[i, column]
            if c == 0.0:
                continue
            for j in range(cols + 1):
                scratch[i, j] -= c * scratch[row, j]
            scratch[i, column] = -c * v
        basic[row], nonbasic[column] = nonbasic[column], basic[row]
    for i in range(rows):
        if basic[i] < k:
            seed[basic[i]] += scratch[i, cols]
    return True


def guided(base, slopes, limits, axis, budget):
    # Disjoint boxes always split at an integer midpoint. Even a
    # completely unsuccessful guide cannot prevent exact enumeration.
    n, k = slopes.shape
    count = axis.shape[1]
    depth = 3 + k * (int(math.ceil(math.log2(count))) + 1)
    left = np.zeros((depth, k), np.int64)
    right = np.full((depth, k), count - 1, np.int64)
    best = np.zeros(k, np.int64)
    gain = base.min()
    cost = 0.0
    size = 1
    visited = 0
    offset = _ceiling(base, slopes)
    # Disable combined pruning if this process flushes subnormals.
    enabled = np.nextafter(0.0, 1.0) > 0.0
    threshold = np.empty(n)
    seed = np.empty(k)
    lo = np.empty(k)
    hi = np.empty(k)
    basic = np.empty(n + k, np.int64)
    nonbasic = np.empty(k + 1, np.int64)
    scratch = np.empty((n + k + 1, k + 2))
    last = np.full(k + 1, -1, np.int64)
    rates = np.zeros(k + 1)
    # Search for a useful incumbent before subdivision. An inaccurate
    # feasibility hint can spoil the starting point only. Every rounded
    # candidate is evaluated against the full active set and debited
    # from the node budget. The original root is still explored.
    limit = np.inf
    for i in range(n):
        u = base[i]
        for j in range(k):
            u += max(slopes[i, j], 0.0)
        limit = min(limit, u)
    lo[:] = 0.0
    hi[:] = 1.0
    trial = np.zeros(k, np.int64)
    floor = gain
    for _ in range(min(5 + int(math.ceil(math.log2(count))), budget // 6)):
        if limit <= floor:
            break
        mid = floor + (limit - floor) * 0.5
        for i in range(n):
            threshold[i] = max(limits[i], mid)
        if not _hint(base, slopes, threshold, lo, hi, scratch, basic, nonbasic, seed):
            break
        fits = True
        for i in range(n):
            x = base[i]
            for j in range(k):
                x += slopes[i, j] * seed[j]
            if not (x >= threshold[i] - 1.0e-12):
                fits = False
                break
        if not fits:
            limit = mid
            continue
        floor = mid
        for nearest in range(2):
            visited += 1
            price = 0.0
            earlier = 0
            for j in range(k):
                x = seed[j]
                v = max(0, min(count - 1, np.searchsorted(axis[j], x)))
                if v > 0 and (
                    nearest == 0
                    and axis[j, v] > x
                    or nearest == 1
                    and x - axis[j, v - 1] <= axis[j, v] - x
                ):
                    v -= 1
                trial[j] = v
                price += axis[j, v]
                if earlier == 0 and v != best[j]:
                    earlier = 1 if v < best[j] else -1
            new_best = np.inf
            for i in range(n):
                y = base[i]
                for j in range(k):
                    y += slopes[i, j] * axis[j, trial[j]]
                if y < limits[i] or y < gain:
                    new_best = -np.inf
                    break
                new_best = min(new_best, y)
            if (
                new_best > gain
                or new_best == gain
                and (price < cost or price == cost and earlier > 0)
            ):
                gain = new_best
                best = trial.copy()
                cost = price
    while size and visited < budget:
        size -= 1
        visited += 1
        low = left[size]
        high = right[size]
        upper = np.inf
        bind = 0
        reject = False
        lower_cost = 0.0
        split = False
        for j in range(k):
            lo[j] = axis[j, low[j]]
            hi[j] = axis[j, high[j]]
            lower_cost += lo[j]
            if hi[j] > lo[j]:
                split = True
        for i in range(n):
            v = base[i]
            for j in range(k):
                coeff = slopes[i, j]
                end = hi[j] if coeff > 0.0 else lo[j]
                v += coeff * end
            threshold[i] = max(limits[i], gain)
            if v < threshold[i]:
                reject = True
                break
            if v < upper:
                bind = i
                upper = v
        if reject or upper == gain and lower_cost > cost:
            continue
        if not split:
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
        if enabled and _cut(offset, slopes, threshold, lo, hi, last, rates):
            continue
        valid = _hint(base, slopes, threshold, lo, hi, scratch, basic, nonbasic, seed)
        if enabled and valid:
            for j in range(k + 1):
                last[j] = nonbasic[j] - k - 1
                rates[j] = scratch[n + k, j]
            if _cut(offset, slopes, threshold, lo, hi, last, rates):
                continue
        coord = -1
        width = -1.0
        for j in range(k):
            if hi[j] <= lo[j]:
                continue
            span = abs(slopes[bind, j]) * (hi[j] - lo[j])
            if coord < 0 or span > width:
                coord = j
                width = span
        shift = (high[coord] + low[coord]) // 2
        focus = 1 if slopes[bind, coord] > 0.0 else 0
        if valid and np.isfinite(seed[coord]):
            middle = (axis[coord, shift] + axis[coord, shift + 1]) * 0.5
            focus = 1 if seed[coord] > middle else 0
        left[size + 1] = low
        right[size + 1] = high
        left[size + focus, coord] = shift + 1
        right[size + 1 - focus, coord] = shift
        size += 2
    return best, gain, visited, size


@lru_cache(maxsize=1)
def compile_guided():
    """Compile the optional fast path without enabling reassociation."""
    from numba import njit
    from numba.extending import register_jitable

    for fn in (_hint, _ceiling, _cut):
        register_jitable(fn)
    return njit(fastmath=False)(guided)
