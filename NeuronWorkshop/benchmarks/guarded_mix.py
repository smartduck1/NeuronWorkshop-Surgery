"""Compare a finite four-cell search with an independent compiled scan.

Both use identical screened rows, the exact same rounded coordinate
fractions and the same row-by-row early exits. Keep the fastest full
enumeration available. The tree's checked time includes input checks,
reconstructing the grid, verifying row screening and full-panel scoring.
Solver-only time is secondary. No host work is included.
"""

import argparse
import time
import sys
from pathlib import Path
from statistics import median
import json
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.guarded_mix import design, solve, engine


def reference():
    from numba import njit

    @njit(fastmath=False)
    def scan(x, u, l, v):
        n = v.shape[1]
        gain = x.min()
        cost = 0.0
        winner = (0, 0, 0, 0)
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(n):
                        estimate = np.inf
                        valid = True
                        for j in range(len(x)):
                            val = (
                                x[j]
                                + u[j, 0] * v[0, a]
                                + u[j, 1] * v[1, b]
                                + u[j, 2] * v[2, c]
                                + u[j, 3] * v[3, d]
                            )
                            if val < gain or val < l[j]:
                                valid = False
                                break
                            estimate = min(estimate, val)
                        if valid:
                            price = v[0, a] + v[1, b] + v[2, c] + v[3, d]
                            if estimate > gain or estimate == gain and price < cost:
                                gain = estimate
                                cost = price
                                winner = (a, b, c, d)
        return winner, gain, cost

    return scan


def experiment(
    source=None,
    *,
    steps=5,
    cases=1200,
    intervals=64,
    seed=617461,
    loss=0.075,
    penalty=1.0,
    method="auto",
):
    if source:
        from safetensors.torch import load_file

        data = load_file(source)
        values = tuple(data[z] for z in ("original", "final", "base", "prediction", "measured"))
    else:
        gen = torch.Generator().manual_seed(seed)
        f = lambda *dims: torch.rand(*dims, generator=gen)
        a = f(4).half() * 0.2
        b = a + (f(4) - 0.5).half() * 0.03
        base = f(2, cases) * 4.0 + 3.0
        base[:, :6] = 1.0 + f(2, 6) * 0.14
        pred = (f(4, cases) - 0.48) * 0.08
        pred[:, :6] = f(4, 6) * 0.38
        actual = base[:, None] + pred[None] + (f(2, 4, cases) - 0.5) * 0.015
        values = a, b, base, pred, actual
    tic = time.perf_counter
    now = tic()
    table, grid = design(*values, maximum_loss=loss, penalty=penalty, intervals=intervals)
    prep = tic() - now
    assert len(grid) == 4
    q = table.active.numpy()
    # Put near-binding rows first in the scan to favor early rejection.
    x = table.origin.numpy()[q]
    u = table.changes.numpy()[q]
    l = table.lower.numpy()[q]
    order = np.argsort(x)
    x, u, l = x[order], u[order], l[order]
    v = table.coordinates.numpy()
    screen = reference()
    now = tic()
    screen(x, u, l, v[:, :4].copy())
    compile_full = tic() - now
    now = tic()
    initial = solve(table, grid, compiled=True, method=method)
    first = tic() - now
    assert initial.certified
    idx = tuple(initial.selected.tolist())
    _, solve_only = engine(method, True, 4, len(v[0]), len(x))
    direct = (table.origin.numpy()[q], table.changes.numpy()[q], table.lower.numpy()[q], v, 1000000)
    reference_call = lambda: screen(x, u, l, v)
    calls = (
        reference_call,
        lambda: solve(table, grid, compiled=True, method=method),
        lambda: solve_only(*direct),
    )
    print(
        "method",
        initial.method,
        "options",
        initial.options,
        "rows",
        initial.retained,
        "nodes",
        initial.nodes,
        "JIT",
        round(first, 3),
        flush=True,
    )
    times = [[], [], []]
    for j in range(steps):
        groups = [None] * 3
        for k in [(i + j) % 3 for i in range(3)]:
            clock = time.perf_counter_ns()
            groups[k] = calls[k]()
            times[k].append((time.perf_counter_ns() - clock) / 1.0e6)
        check, out, cold = groups
        assert check[0] == idx == tuple(out.selected.tolist()) == tuple(cold[0].tolist())
        assert initial.floor == out.floor == check[1] == cold[1] and out.certified
        print("rep", j, "ms", [round(t[-1], 4) for t in times], flush=True)
    ratio = median(times[0]) / median(times[1])
    other = median(times[0]) / median(times[2])
    print("speed checked", round(ratio, 2), "kernel", round(other, 2), flush=True)
    return dict(
        method=initial.method,
        seed=seed,
        source="local" if source else "synthetic",
        steps=steps,
        intervals=intervals,
        options=initial.options,
        nodes=initial.nodes,
        shrink=initial.options / initial.nodes,
        full_ms=times[0],
        checked_ms=times[1],
        kernel_ms=times[2],
        ratio=ratio,
        kernel_ratio=other,
        selected=idx,
        objective=initial.floor,
        slack=initial.gap,
        rows=initial.rows,
        active=initial.retained,
        prepare=prep,
        first=first,
        compile_full=compile_full,
        loss=loss,
        penalty=penalty,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("tree", "guided", "auto"), default="auto")
    p.add_argument("--source")
    p.add_argument("--write", type=Path, required=True)
    for k, v in dict(
        steps=5, cases=1200, intervals=64, seed=617461, loss=0.075, penalty=1.0
    ).items():
        p.add_argument("--" + k, type=type(v), default=v)
    opts = vars(p.parse_args())
    out = opts.pop("write")
    if out.exists():
        p.error("output exists")
    value = experiment(**opts)
    with out.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=1, allow_nan=False)
