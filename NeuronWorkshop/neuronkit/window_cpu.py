"""Optional fused CPU loop for repeated frontier calculations.

Use through frontier.windows(..., engine="numba"). Import and compilation
are lazy. No machine code is shipped, downloaded, or cached on disk.
"""

import numpy as np
from functools import lru_cache
import torch
from .graft import _require


def _walk(a, b, y, m, ids, required, explicit):
    n, c = a.shape
    keys = np.empty(n, np.int64)
    low = np.empty(n, np.float64)
    high = np.empty(n, np.float64)
    opens = np.empty(n, np.int64)
    closes = np.empty(n, np.int64)
    protected = np.empty(n, np.bool_)
    count = 0
    for i in range(n):
        k = y[i]
        v = a[i, k]
        u = b[i, k]
        hold = True
        lo = 0.0
        hi = 1.0
        for j in range(c):
            if j == k:
                continue
            x = a[i, j]
            p = v - x - m[i]
            q = u - b[i, j] - m[i]
            if not np.isfinite(p) or not np.isfinite(q):
                raise ValueError("score difference overflow")
            if x > v or (x == v and j < k):
                hold = False
            if p >= 0 and q >= 0:
                continue
            if p < 0 and q < 0:
                lo = 2.0
                hi = -1.0
                continue
            z = max(abs(p), abs(q))
            pa = abs(p) / z
            point = pa / (pa + abs(q) / z)
            if p < 0:
                lo = max(lo, point)
            else:
                hi = min(hi, point)
        if explicit:
            hold = required[i]
        if i == 0 or ids[i] != ids[i - 1]:
            keys[count] = ids[i]
            low[count] = lo
            high[count] = hi
            protected[count] = hold
            opens[count] = i
            closes[count] = i
            count += 1
        else:
            g = count - 1
            if lo > low[g]:
                low[g] = lo
                opens[g] = i
            if hi < high[g]:
                high[g] = hi
                closes[g] = i
            if explicit:
                protected[g] = protected[g] or hold
            else:
                protected[g] = protected[g] and hold
    return (
        keys[:count],
        low[:count],
        high[:count],
        protected[:count],
        opens[:count],
        closes[:count],
    )


@lru_cache(maxsize=1)
def _compile():
    try:
        from numba import njit
    except ImportError as exc:
        raise ImportError("Install numba or use engine='torch' for this calculation") from exc
    return njit(fastmath=False, cache=False)(_walk)


def run(start, end, truth, need, group, required):
    from .frontier import Windows

    _require(start.device.type == "cpu", "numba backend is CPU only")
    n = len(start)
    mask = torch.zeros(n, dtype=torch.bool) if required is None else required
    ids = torch.arange(n) if group is None else group
    args = (start.double(), end.double(), truth, need, ids, mask)
    order = None
    if not (ids[1:] >= ids[:-1]).all():
        order = torch.argsort(ids, stable=True)
        args = tuple(x[order] for x in args)
    arrays = [x.detach().resolve_neg().contiguous().numpy() for x in args]
    results = [torch.from_numpy(v) for v in _compile()(*arrays, required is not None)]
    if order is not None:
        results[-2] = order[results[-2]]
        results[-1] = order[results[-1]]
    return Windows(*results)


@lru_cache(maxsize=1)
def _parallel():
    """Direct grid histogram. The branch-free merge never flattens grid x rows."""
    try:
        import numba
    except ImportError as exc:
        raise ImportError("Install numba or use engine='torch'") from exc

    @numba.njit(parallel=True, fastmath=False, cache=False)
    def count(a, b, y, margin, ids, x):
        n, c = a.shape
        m = len(x)
        low = np.empty(n, np.float64)
        high = np.empty(n, np.float64)
        # Validate every comparison, even after a previous decision has
        # permanently excluded its group. No shared counters in this loop.
        for i in numba.prange(n):
            k = y[i]
            if k < 0 or k >= c or not np.isfinite(margin[i]) or margin[i] <= 0.0:
                low[i] = -1.0
                high[i] = -1.0
                continue
            first = a[i, k]
            last = b[i, k]
            lo = 0.0
            hi = 1.0
            for j in range(c):
                if j == k:
                    continue
                u = first - a[i, j] - margin[i]
                v = last - b[i, j] - margin[i]
                if not np.isfinite(u) or not np.isfinite(v):
                    lo = -1.0
                    break
                if u >= 0.0:
                    if v >= 0.0:
                        continue
                elif v < 0.0:
                    lo = 2.0
                    hi = -1.0
                    continue
                scale = max(abs(u), abs(v))
                t = abs(u) / scale
                pos = t / (t + abs(v) / scale)
                if u < 0.0:
                    lo = max(lo, pos)
                else:
                    hi = min(hi, pos)
            low[i] = lo
            high[i] = hi
        # Sorting is handled by the wrapper, shared endpoints are closed.
        levels = np.zeros(m + 1, dtype=np.int64)
        prior = 0.0
        for i in range(m):
            if not np.isfinite(x[i]) or x[i] < prior or x[i] > 1.0:
                raise ValueError("need sorted strengths in [0,1]")
            prior = x[i]
        left = 0.0
        right = 1.0
        for i in range(n):
            if low[i] < 0.0:
                raise ValueError("invalid target, margin or score difference")
            left = max(left, low[i])
            right = min(right, high[i])
            if i + 1 < n and ids[i + 1] == ids[i]:
                continue
            if left <= right:
                l = 0 if left == 0.0 else np.searchsorted(x, left)
                r = m if right == 1.0 else np.searchsorted(x, right, side="right")
                levels[l] += 1
                levels[r] -= 1
            left = 0.0
            right = 1.0
        for j in range(1, m):
            levels[j] += levels[j - 1]
        return levels[:m]

    return count


def histogram(start, end, truth, margin, group, strengths):
    def arr(t):
        if t.requires_grad:
            t = t.detach()
        if t.is_neg():
            t = t.resolve_neg()
        if not t.is_contiguous():
            t = t.contiguous()
        return t.numpy()

    def f64(t):
        return arr(t if t.dtype == torch.float64 else t.double())

    a, b, y = f64(start), f64(end), arr(truth)
    m = f64(margin)
    ids = np.arange(len(a), dtype=np.int64) if group is None else arr(group)
    x = f64(strengths)
    if not (ids[1:] >= ids[:-1]).all():
        z = np.argsort(ids, kind="stable")
        a, b, y, m, ids = a[z], b[z], y[z], m[z], ids[z]
    return torch.from_numpy(_parallel()(a, b, y, m, ids, x))
