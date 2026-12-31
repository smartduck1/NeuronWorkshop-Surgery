"""Independent three-voter searches on a series of projection tables.

Compare the portable exact query, the optional compiled series API,
and a compiled triple loop with a greedy lower bound and row ordering.
Includes table validation and allocating the series result. Loading data,
computing projections and checking the reference are outside the timer.
Each first call includes any compilation performed in this process.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import platform
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.support_series import solve
from benchmarks.support_cover import compiled, seconds


def experiment(tables, *, repeats=5):
    if not (
        tables.ndim == 3
        and 1 <= tables.shape[0] <= 128
        and 1 <= tables.shape[1] <= 63
        and 3 <= tables.shape[2] <= 2048
        and 1 <= repeats <= 31
    ):
        raise ValueError("use at most 128 tables of up to 63 rows by 2048 columns")
    base = solve(tables, limit=3)
    if not np.array_equal(base.lower, base.upper):
        raise ValueError("unresolved portable score")
    _, bounded = compiled()
    jobs = {
        "bounded": lambda x: np.asarray([bounded(a) for a in x]),
        "portable": lambda x: solve(x, limit=3).lower,
        "batch": lambda x: solve(x, limit=3, engine="numba").lower,
    }

    def check(v):
        if not np.array_equal(v, base.lower):
            raise AssertionError("inconsistent optimum")

    results = {}
    for key, fn in jobs.items():
        start, v = seconds(fn, tables, 1)
        check(v)
        elapsed, v = seconds(fn, tables, 1)
        check(v)
        results[key] = dict(
            first=start,
            warmup=elapsed,
            loops=min(2048, max(1, round(0.08 / max(elapsed, 1.0e-10)))),
            runs=[],
        )
    for r in range(repeats):
        names = list(jobs)
        for name in names[r % len(names) :] + names[: r % len(names)]:
            m = results[name]
            elapsed, v = seconds(jobs[name], tables, m["loops"])
            check(v)
            m["runs"].append(elapsed)
    fast = solve(tables, engine="numba")
    if not fast.verify(tables, prove=True):
        raise AssertionError("rejected certificate")
    for row in results.values():
        row["median"] = statistics.median(row["runs"])
        row["relative"] = row["median"] / statistics.median(results["batch"]["runs"])
        row["conservative"] = min(row["runs"]) / max(results["batch"]["runs"])
    return dict(
        shape=list(tables.shape),
        verified=True,
        lower=fast.lower.tolist(),
        witness=fast.columns.tolist(),
        costs=results,
        repeats=repeats,
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        version=str(torch.__version__),
        numpy=np.__version__,
        architecture=platform.machine(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.tables:
        from safetensors import safe_open

        with safe_open(args.tables, framework="numpy") as f:
            data = f.get_tensor("tables").astype(np.float64)
    else:
        if not 1 <= args.count <= 128 or not 3 <= args.size <= 2048:
            raise ValueError("reduce trial dimensions")
        data = np.random.default_rng(892134).standard_normal((args.count, 15, args.size))
    result = experiment(data, repeats=args.repeats)
    result["source"] = "observed" if args.tables else "synthetic"
    message = json.dumps(result, allow_nan=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(message + "\n")
    print(message)
