"""Compare the grouped event search against independent compiled interval sweeps.

Run with the benchmarks directory's parent on the Python module path.
The reference reduces each trial to one valid clock interval per lead
setting, then scans counts over clocks. No dense grid or Python scoring
loop. Alternative reference visits only distinct boundary settings.
Use small grids first. Compilation and each build are timed separately.
"""

from __future__ import annotations
import time, statistics
import torch
import numpy as np
from numba import njit
from neuronkit.phase_surface import select
from neuronkit.event_index import Index


@njit(fastmath=False)
def _scan(edges, limit, rows, last, trial, points, nclock, index):
    # Highest permitted clock, inclusive of positive endpoints.
    n = len(points)
    L = np.zeros(n, dtype=np.int64)
    B = np.zeros(nclock + 1, dtype=np.int64)
    best = -1
    ix = -1
    iy = -1
    for lead in index:
        L.fill(0)
        for i in range(len(rows)):
            if lead < last[i] and rows[i, 0] > L[trial[i]]:
                L[trial[i]] = rows[i, 0]
        B.fill(0)
        for i in range(n):
            if L[i] < edges[i] and lead < limit[i]:
                B[L[i]] += points[i]
                B[edges[i]] -= points[i]
        score = 0
        for clock in range(nclock):
            score += B[clock]
            if score > best or (score == best and clock < ix):
                best = score
                ix = clock
                iy = lead
    return ix, iy, best


def reference(args, compressed):
    s, p, t, g, x, y, w, hard = args
    # Independent reductions with right/left endpoint ties.
    n = len(w)
    z, index = p.double().topk(2, 1)
    gap = (z[:, 0] - z[:, 1]).numpy()
    correct = (index[:, 0] == t).numpy()
    positive = (t >= 0).numpy()
    neg = ~positive
    row = g.numpy()

    def limits(grid, values):
        stop = np.full(n, len(grid), dtype=np.int64)
        p = np.where(positive)[0]
        end = np.searchsorted(grid[:, 1].numpy(), values[p], side="right")
        end[~correct[p]] = 0
        np.minimum.at(stop, row[p], end)
        begin = np.searchsorted(grid[:, 0].numpy(), values[neg], side="left")
        return stop, begin

    right, left = limits(x, s.numpy().astype(np.float64))
    bottom, top = limits(y, gap)
    axis = np.arange(len(y), dtype=np.int64)
    if compressed:
        events = np.unique(np.r_[np.int64(0), bottom, top])
        axis = events[events < len(y)]
    points = (w + hard.long() * (int(w.sum()) + 1)).numpy()
    # Skip negatives that cannot block any setting.
    useful = (left > 0) & (top > 0) & (points[row[neg]] > 0)
    return _scan(
        right, bottom, left[useful, None], top[useful], row[neg][useful], points, len(x), axis
    )


def study(args, *, repeat=5, portable=True):
    assert 1 <= repeat <= 21
    s, p, t, g, x, y, w, hard = args
    kwargs = dict(priority=w, protected=hard)

    def build():
        return Index(s, p, t, g, x, y)

    def timed(fn):
        start = time.perf_counter()
        out = fn()
        return (time.perf_counter() - start) * 1000.0, out

    def entry(r):
        return (*r.index, r.report["score"])

    setup = {}
    # Prewarm on the actual dtype. Exclude reference calls from compiled search.
    separate = (*args[:4], x[: min(len(x), 59)], y[: min(len(y), 53)], *args[6:])
    setup["compiled_reference_first"], _ = timed(lambda: reference(separate, False))
    setup["build_first"], tape = timed(build)
    setup["index_first"], answer = timed(
        lambda: tape.search(**kwargs, compiled=True, method="tree")
    )
    reference_value = entry(answer)
    if portable:
        setup["portable"], result = timed(lambda: tape.search(**kwargs))
        assert entry(result) == reference_value

    def rebuild():
        return entry(build().search(**kwargs, compiled=True, method="tree"))

    experiments = {
        "full_intervals": lambda: reference(args, False),
        "compressed_intervals": lambda: reference(args, True),
        "rebuild": rebuild,
        "reuse": lambda: entry(tape.search(**kwargs, compiled=True, method="tree")),
        "uncached": lambda: entry(select(s, p, t, g, x, y, **kwargs, compiled=True, method="tree")),
    }
    samples = {k: [] for k in experiments}
    for i in range(repeat):
        for k in list(experiments) if i % 2 == 0 else list(reversed(experiments)):
            ms, out = timed(experiments[k])
            assert out == reference_value, (k, out, reference_value)
            samples[k].append(ms)
    medians = {k: statistics.median(v) for k, v in samples.items()}
    return dict(
        setup_ms=setup,
        measurements_ms=samples,
        median_ms=medians,
        full_ratio=medians["full_intervals"] / medians["reuse"],
        condensed_ratio=medians["compressed_intervals"] / medians["reuse"],
        result=answer.report,
        winner=answer.index,
        reason="Repeated search on identical evidence. Reference reduces complete trials to intervals for each lead setting. The condensed version also skips constant lead spans.",
    )


def demo():
    gen = torch.Generator().manual_seed(891)
    n = 680
    g = torch.randperm(n * 12, generator=gen) % n
    z = torch.randn(len(g), 3, generator=gen)
    s = torch.randn(len(g), generator=gen) * 0.15
    t = torch.where(torch.rand(len(g), generator=gen) < 0.10, z.argmax(1), -1)
    s[t >= 0] += 0.45
    a = torch.linspace(-0.1, 0.7, 4001)
    b = torch.linspace(0.001, 1.0, 3001)
    return (
        s,
        z,
        t,
        g,
        torch.stack([a, a + 0.005], 1),
        torch.stack([b, b + 0.005], 1),
        torch.ones(n, dtype=torch.long),
        torch.rand(n, generator=gen) < 0.1,
    )


if __name__ == "__main__":
    print(study(demo(), repeat=3))
