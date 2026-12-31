"""Optional exact CPU search for up to three voters on at most 63 remaining rows.

Each direction is a machine-word bit set. Branch only on directions
covering a required row. A failed upper-bound check falls back to a
binary search of candidate thresholds. All comparisons use actual table
values, including ties. No incidence matrix over triples is stored.
"""

from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def _loop():
    try:
        from numba import njit
    except ImportError as err:
        raise ImportError("Install numba or select engine='portable' for strongest.") from err

    @njit(inline="always")
    def anchor(left, counts):
        row = -1
        least = 2147483647
        for i in range(len(counts)):
            if left & (1 << i) and counts[i] < least:
                row = i
                least = counts[i]
        return row

    @njit(fastmath=False)
    def trial(data, t, limit, budget, sets, counts, index):
        # Return zero if impossible and -1 if the node budget ran out.
        n, m = data.shape
        sets[:] = 0
        for i in range(n):
            seen = 0
            bit = 1 << i
            for j in range(m):
                if data[i, j] >= t:
                    sets[j] |= bit
                    index[i, seen] = j
                    seen += 1
            if seen == 0:
                return 0, -1, -1, -1
            counts[i] = seen
        allbits = (1 << n) - 1
        first = anchor(allbits, counts)
        if first < 0:
            raise ValueError("inconsistent initial mask")
        for a in range(counts[first]):
            i = index[first, a]
            if sets[i] == allbits:
                return 1, i, -1, -1
        if limit == 1:
            return 0, -1, -1, -1
        if budget[0] == 0:
            return -1, -1, -1, -1
        budget[0] -= 1
        for a in range(counts[first]):
            i = index[first, a]
            left = allbits & ~sets[i]
            second = anchor(left, counts)
            if second < 0:
                raise ValueError("inconsistent pair mask")
            if budget[0] == 0:
                return -1, -1, -1, -1
            budget[0] -= 1
            for b in range(counts[second]):
                j = index[second, b]
                if left & sets[j] == left:
                    return 2, i, j, -1
            if limit == 2:
                continue
            for b in range(counts[second]):
                j = index[second, b]
                remain = left & ~sets[j]
                tail = anchor(remain, counts)
                if tail < 0:
                    raise ValueError("inconsistent triple mask")
                if budget[0] == 0:
                    return -1, -1, -1, -1
                budget[0] -= 1
                for c in range(counts[tail]):
                    k = index[tail, c]
                    if remain & sets[k] == remain:
                        return 3, i, j, k
        return 0, -1, -1, -1

    @njit(fastmath=False)
    def greedy(data, limit, ceiling):
        """Try to hit the analytic ceiling before allocating bitsets."""
        n, m = data.shape
        upper = ceiling.min()
        chosen = np.full(3, -1, dtype=np.int64)
        best = np.full(n, -np.inf)
        for slot in range(limit):
            if slot + 1 == limit:
                # Intersect the remaining requirements directly.
                j = -1
                hard = -1
                for row in range(n):
                    if best[row] < upper and (hard < 0 or ceiling[row] < ceiling[hard]):
                        hard = row
                if hard < 0:
                    break
                for a in range(m):
                    if data[hard, a] < upper:
                        continue
                    ok = True
                    for i in range(n):
                        if best[i] < upper and data[i, a] < upper:
                            ok = False
                            break
                    if ok:
                        j = a
                        break
                if j < 0:
                    return chosen, 0
            else:
                hard = -1
                for i in range(n):
                    if best[i] < upper and (hard < 0 or ceiling[i] < ceiling[hard]):
                        hard = i
                if hard < 0:
                    break
                j = -1
                for candidate in range(m):
                    if data[hard, candidate] == ceiling[hard]:
                        j = candidate
                        break
                if j < 0:
                    return chosen, 0
            chosen[slot] = j
            for i in range(n):
                best[i] = max(best[i], data[i, j])
        critical = 0
        for i in range(n):
            if best[i] < upper:
                return chosen, 0
            if best[i] == upper:
                critical |= 1 << i
        return chosen, critical

    @njit(fastmath=False)
    def search(data, limit, max_nodes):
        n, m = data.shape
        if n > 63 or n < 1 or m < 1 or m >= 2147483647 or limit < 1 or limit > 3:
            raise ValueError("compiled cover geometry")
        minima = np.full(m, np.inf)
        high = np.inf
        invalid = False
        for i in range(n):
            ceiling = -np.inf
            for j in range(m):
                s = data[i, j]
                invalid |= not np.isfinite(s)
                minima[j] = min(minima[j], s)
                ceiling = max(ceiling, s)
            high = min(high, ceiling)
        if invalid:
            raise ValueError("nonfinite coverage scores")
        chosen = np.full(3, -1, dtype=np.int64)
        chosen[0] = np.argmax(minima)
        lower = minima[chosen[0]]
        if limit == 1:
            high = lower
        sets = np.empty(m, dtype=np.int64)
        counts = np.empty(n, dtype=np.int64)
        index = np.empty((n, m), dtype=np.int32)
        budget = np.full(1, max_nodes, dtype=np.int64)
        calls = 0
        if lower < high:
            calls = 1
            count, p, q, r = trial(data, high, limit, budget, sets, counts, index)
            if count > 0:
                chosen[0] = p
                chosen[1] = q
                chosen[2] = r
                lower = high
            elif count == 0:
                flat = data.flatten()
                values = np.sort(flat[(flat >= lower) & (flat < high)])
                a, b = 0, len(values) - 1
                while a < b:
                    h = (a + b + 1) // 2
                    count, p, q, r = trial(data, values[h], limit, budget, sets, counts, index)
                    calls += 1
                    if count < 0:
                        break
                    if count == 0:
                        b = h - 1
                    else:
                        chosen[0] = p
                        chosen[1] = q
                        chosen[2] = r
                        a = h
                high = values[b]
        attained = np.inf
        critical = 0
        for i in range(n):
            peak = -np.inf
            for j in chosen:
                if j >= 0:
                    peak = max(peak, data[i, j])
            if peak < attained:
                attained = peak
                critical = 0
            if peak == attained:
                critical |= 1 << i
        if attained < lower or attained > high:
            raise ValueError("inconsistent coverage witness")
        return chosen, attained, high, critical, calls, max_nodes - budget[0]

    return greedy, search


def run(x, k, max_nodes):
    greedy, exact = _loop()
    if 1 <= x.shape[0] <= 63 and x.shape[1] > 0 and 1 < k <= 3 and max_nodes >= k:
        heights = x.max(axis=1)
        if not (np.isfinite(heights.max()) and np.isfinite(x.min())):
            raise ValueError("nonfinite coverage scores")
        chosen, critical = greedy(x, k, heights)
        if critical:
            upper = float(heights.min())
            return chosen, upper, upper, critical, 1, 0
    return exact(x, k, max_nodes)
