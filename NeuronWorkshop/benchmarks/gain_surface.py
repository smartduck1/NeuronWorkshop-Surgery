"""Compare the indexed solution with two compiled references.

Brute scores every gain using literal division, clipping and comparisons.
The dense prefix reference uses the same rectangles but inspects the
entire objective table. Time the construction of rectangle edges on both
optimized paths. Report compilation separately. No model or CUDA required.
"""

import torch
import numpy as np
from time import perf_counter
import statistics, sys, json
from numba import njit
from neuronkit.angular_mix import measure
from neuronkit.gain_surface import solve, _kernels


@njit(fastmath=False)
def direct(p, r, live, lower, upper, minimum, maximum, t, f, values):
    n = len(p)
    score = -1
    ix = iy = -1
    d = np.empty(n, dtype=np.float64)
    for i in range(len(t)):
        for q in range(n):
            d[q] = r[q] / t[i]
        for j in range(len(f)):
            w = 0
            s = f[j]
            for q in range(n):
                z = min(maximum, max(minimum, max(s, d[q]) - p[q])) if live[q] else minimum
                w += values[q] * int((z >= lower[q]) & (z <= upper[q]))
            if w > score:
                score = w
                ix = i
                iy = j
    return ix, iy, score


@njit(fastmath=False)
def dense(a, b, values, nt, nf):
    table = np.zeros((nt + 1, nf + 1), dtype=np.int64)
    for i in range(len(a)):
        table[a[i], b[i]] += values[i]
    # Accumulate in descending order, so last tie is first in row-major.
    ix = iy = -1
    best = -1
    col = np.zeros(nf, dtype=np.int64)
    for i in range(nt - 1, -1, -1):
        s = 0
        for j in range(nf - 1, -1, -1):
            col[j] += table[i + 1, j + 1]
            s += col[j]
            if s >= best:
                best = s
                ix = i
                iy = j
    return ix, iy, best


def timed(fn):
    tic = perf_counter()
    r = fn()
    return (perf_counter() - tic) * 1000.0, r


def run(pair, band, n=769, reps=5):
    if type(n) is not int or not 1 <= n <= 4096 or not 1 <= reps <= 21:
        raise ValueError("bad benchmark dimensions")
    p = pair.validate()
    t = torch.linspace(4.0, 0.12, n, dtype=torch.double)
    f = torch.linspace(0.04, 5.0, n, dtype=torch.double)
    x = [u.numpy() for u in (p.p, p.r, p.incoming, band.lower, band.upper)]
    args = (*x, 1.0, 8.0, t.numpy(), f.numpy())
    points = np.ones(len(p.p), dtype=np.int64)
    delta = np.concatenate((points, -points))

    def slow():
        return direct(*args, points)

    def flat():
        w, h = _kernels()[0](*args)
        return dense(w, h, delta, n, n)

    def study():
        v = solve(pair, band, t, f, compiled=True)
        return (*v.index, v.report["score"])

    tasks = dict(scan=slow, tree=study, table=flat)
    cold = {}
    warm = {k: [] for k in tasks}
    order = list(tasks)
    ref = None
    for step in range(reps + 1):
        for key in order:
            d, q = timed(tasks[key])
            if ref is None:
                ref = q
            if q != ref:
                raise ValueError((q, ref))
            if step == 0:
                cold[key] = d
            else:
                warm[key].append(d)
            print(step, key, round(d, 3), q, flush=True)
        order = order[1:] + order[:1]
    med = {k: statistics.median(h) for k, h in warm.items()}
    return dict(
        width=n,
        options=n * n,
        rows=len(p.p),
        objective=ref,
        equivalent=True,
        cold_ms=cold,
        warm_ms=warm,
        median=med,
        speed_vs_direct=med["scan"] / med["tree"],
        speed_vs_table=med["table"] / med["tree"],
        density_bytes=8 * (n + 1) ** 2,
        scope="CPU double gain and integer interval count. Times exclude constructing input geometry. No neural forward or model quality included.",
    )


def example(n=2048):
    g = torch.Generator().manual_seed(83472)
    old = torch.randn((n, 8), generator=g)
    new = old * 0.35 + torch.randn((n, 8), generator=g)
    pair = measure(old, new)
    return pair, pair.band(earlier_tangent=1.5, incoming_tangent=0.8)


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = run(*example(), n=int(sys.argv[1]) if len(sys.argv) > 1 else 257, reps=3)
    print(json.dumps(result, indent=2))
