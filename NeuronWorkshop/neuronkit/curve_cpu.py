"""Optional CPU histogram for normalized strength scans with many alternatives.

Search for changes in individual comparisons on monotone subintervals.
Combine all potential event positions within a group. Re-evaluate the
whole group only at those positions. The result spans every grid point.
No per-machine binaries are shipped or stored.
"""

from functools import lru_cache
from math import sqrt
import numpy as np
import torch
from .graft import _require
from .ranking import _accept, _expand
from .systems import finite


@lru_cache(maxsize=1)
def _compile():
    try:
        from numba import njit
    except ImportError as err:
        raise ImportError("Install numba or use Line.scan for the reference solver.") from err

    @njit(inline="always", fastmath=False)
    def passed(k, steps, a, b, c, q, g, h, strict):
        t = k / steps
        val = a + b * t + c * sqrt(q + t * (2 * g + t * h))
        return val > 0 if strict else val >= 0

    @njit(fastmath=False)
    def edges(buf, n, steps, a, b, c, q, g, h, strict):
        # Differentiate to locate the only possible change in monotonicity.
        w = 1.0 if c >= 0 else -1.0
        first = w * (b * sqrt(q) + c * g)
        last = w * (b * sqrt(q + 2 * g + h) + c * (g + h))
        turn = steps + 1
        if c != 0.0 and first < 0.0 and last > 0.0:
            left = 0
            right = steps
            while left + 1 < right:
                m = (left + right) // 2
                t = m / steps
                sign = w * (b * sqrt(q + t * (2 * g + t * h)) + c * (g + t * h))
                if sign >= 0.0:
                    right = m
                else:
                    left = m
            turn = right
            buf[n] = turn
            n += 1
        # Both edges adjacent to a continuous extremum matter. A range
        # can consist of a single winning point.
        for part in range(2):
            if part == 0:
                lower = 0
                upper = turn - 1
            else:
                lower = turn
                upper = steps
            if lower >= upper:
                continue
            before = passed(lower, steps, a, b, c, q, g, h, strict)
            if passed(upper, steps, a, b, c, q, g, h, strict) == before:
                continue
            while lower + 1 < upper:
                center = (lower + upper) // 2
                if passed(center, steps, a, b, c, q, g, h, strict) == before:
                    lower = center
                else:
                    upper = center
            buf[n] = upper
            n += 1
        return n

    @njit(fastmath=False)
    def tally(A, L, D, Q, S, ok, margin, group, must, preset, steps, capacity):
        n, c = A.shape
        points = np.empty(capacity, np.int64)
        good = np.zeros(steps + 2, np.int64)
        lost = np.zeros(steps + 2, np.int64)
        i = 0
        while i < n:
            stop = i + 1
            while stop < n and group[stop] == group[i]:
                stop += 1
            points[0] = 0
            points[1] = steps + 1
            used = 2
            kept = True
            protected = False
            for r in range(i, stop):
                q, g, h = Q[r, 0], Q[r, 1], Q[r, 2]
                at = 0.0 if h == 0.0 else min(1.0, max(0.0, -g / h))
                lo = sqrt(q + at * (2 * g + at * h))
                hi = sqrt(max(q, q + 2 * g + h))
                before = -np.inf
                win = -1
                M = S[r] * margin[r]
                for j in range(c):
                    f = (L[r, j] + sqrt(q) * A[r, j]) / S[r]
                    if f > before:
                        win = j
                        before = f
                    if not ok[r, j]:
                        continue
                    for k in range(c):
                        if ok[r, k]:
                            continue
                        a = (L[r, j] - L[r, k]) - M
                        b = D[r, j] - D[r, k]
                        amp = A[r, j] - A[r, k]
                        extra = 1.0e-10 * (abs(a) + abs(b) + abs(amp * hi) + 1.0)
                        if a + min(b, 0.0) + min(amp * lo, amp * hi) > extra:
                            continue
                        if a + max(b, 0.0) + max(amp * lo, amp * hi) < -extra:
                            continue
                        if used + 3 > len(points):
                            raise ValueError("curve event overhead")
                        used = edges(
                            points, used, steps, a, b, amp, q, g, h, margin[r] == 0.0 and j > k
                        )
                if not ok[r, win]:
                    kept = False
                if must[r]:
                    protected = True
            if not preset:
                protected = kept
            if used > 2:
                points[:used].sort()
            for k in range(used - 1):
                ix = points[k]
                if ix >= points[k + 1]:
                    continue
                passed_group = True
                for r in range(i, stop):
                    q, g, h = Q[r, 0], Q[r, 1], Q[r, 2]
                    passed_row = False
                    for j in range(c):
                        if not ok[r, j]:
                            continue
                        best = True
                        M = S[r] * margin[r]
                        for u in range(c):
                            if ok[r, u]:
                                continue
                            if not passed(
                                ix,
                                steps,
                                (L[r, j] - L[r, u]) - M,
                                D[r, j] - D[r, u],
                                A[r, j] - A[r, u],
                                q,
                                g,
                                h,
                                margin[r] == 0.0 and j > u,
                            ):
                                best = False
                                break
                        if best:
                            passed_row = True
                            break
                    if not passed_row:
                        passed_group = False
                        break
                if passed_group:
                    good[ix] += 1
                    good[points[k + 1]] -= 1
                elif protected:
                    lost[ix] += 1
                    lost[points[k + 1]] -= 1
            i = stop
        return np.cumsum(good[:-1]), np.cumsum(lost[:-1])

    return tally


@torch.no_grad()
def histogram(
    line, accepted, *, group=None, required=None, margin=0.0, steps=4096, max_bytes=512 * 1024**2
):
    """Compiled sweep. Returns CPU tensors of completed groups and missed guards.

    Pass a Line from NormPath.line. Options match Line.scan. Use the
    reference implementation when Numba is unavailable or to inspect
    individual intervals. Numerical ties need a full host replay.
    """
    from .curves import Line, _validate

    _require(
        isinstance(line, Line)
        and type(steps) is int
        and 1 <= steps <= 10**9
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid curve settings",
    )
    _validate(line)
    t = line.base
    n, c = t.shape
    _require(
        t.device.type == "cpu"
        and all(
            u is None
            or (
                isinstance(u, torch.Tensor)
                and u.device == t.device
                and u.dtype == kind
                and u.shape == (n,)
            )
            for u, kind in ((group, torch.long), (required, torch.bool))
        ),
        "need CPU groups and required flags",
    )
    estimate = 8 * (n * (64 + 9 * c) + 6 * (steps + 2))
    _require(estimate < max_bytes, "histogram exceeds budget")
    ids = torch.arange(n) if group is None else group
    declared = required is not None
    must = required if declared else torch.zeros(n, dtype=torch.bool)
    flags = _accept(accepted, t)
    gap = _expand(margin, n, t)
    _require(gap.min() >= 0 and finite(gap * line.scale), "invalid margin")
    args = (t, line.anchor, line.step, line.q, line.scale, flags, gap, ids, must)
    if bool((ids[1:] < ids[:-1]).any()):
        ix = ids.argsort(stable=True)
        args = tuple(b[ix] for b in args)
    # At most three critical positions per valid-invalid pair.
    max_group = int(args[7].unique_consecutive(return_counts=True)[1].max())
    capacity = 3 * max_group * (c * c // 4) + 2
    _require(estimate + 8 * capacity <= max_bytes, "group too large for curve workspace")
    # Exclude inputs outside the supported numerical range of the fused
    # comparisons. Avoid dependence on which branches happen to be taken.
    _require(
        all(float(b.abs().max()) <= 1.0e70 for b in (*args[:5], gap))
        and float(line.scale.min()) >= 1.0e-70,
        "extreme curve scale",
    )

    def array(x):
        return x.detach().clone(memory_format=torch.contiguous_format).numpy()

    hits, missing = _compile()(*(array(x) for x in args), declared, steps, capacity)
    return torch.from_numpy(hits), torch.from_numpy(missing)
