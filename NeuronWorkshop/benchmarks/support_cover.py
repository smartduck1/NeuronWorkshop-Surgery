"""Exact choice of three directions from a precomputed activation gap table.

Compare the packed support solver with exhaustive NumPy, a compiled
fused loop, and a compiled search using row bounds and a good initial
solution. Each method must maximize the same worst-case margin.
Fitting directions, acquiring activations and testing the host are
outside this table search. The hidden states are not bundled.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import platform
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.support_cover import strongest


def exhaustive(x):
    """Cache each pair once. Combine with each preceding candidate only."""
    n, m = x.shape
    pairs = np.triu_indices(m, k=1)
    pair = np.maximum(x[:, pairs[0]], x[:, pairs[1]]).copy(order="C")
    start = np.searchsorted(pairs[0], np.arange(m) + 1)
    tmp = np.empty_like(pair)
    row = np.empty(pair.shape[1], dtype=x.dtype)
    best = -np.inf
    for i in range(m - 2):
        s = slice(start[i], None)
        z = tmp[:, s]
        np.maximum(pair[:, s], x[:, i : i + 1], out=z)
        np.min(z, axis=0, out=row[s])
        best = max(best, row[s].max())
    return float(best)


def compiled():
    from numba import njit

    @njit(fastmath=False)
    def scan(directions, exact_upper, incumbent, bounded):
        m, n = directions.shape
        best = incumbent
        for i in range(m - 2):
            if bounded and best >= exact_upper:
                return best
            for j in range(i + 1, m - 1):
                for k in range(j + 1, m):
                    v = np.inf
                    for row in range(n):
                        v = min(v, max(directions[i, row], directions[j, row], directions[k, row]))
                        if bounded and v <= best:
                            break
                    best = max(best, v)
        return best

    def naive(x):
        return scan(np.ascontiguousarray(x.T), 0.0, -np.inf, False)

    def trimmed(x):
        # Every row's score is bounded by that row's maximum. Consider
        # hard rows first and start from a feasible greedy lower bound.
        limit = x.max(axis=1)
        idx = np.argsort(limit)
        low = np.full(len(x), -np.inf)
        for _ in range(3):
            i = np.argmax(np.maximum(x, low[:, None]).min(0))
            low = np.maximum(low, x[:, i])
        return scan(np.ascontiguousarray(x[idx].T), float(limit.min()), float(low.min()), True)

    return naive, trimmed


def source(path, size, n, seed):
    if path:
        from safetensors.torch import load_file

        data = load_file(path)["gaps"]
    else:
        data = torch.randn(
            n, size, dtype=torch.double, generator=torch.Generator().manual_seed(seed)
        )
    if data.ndim != 2 or not (
        1 <= len(data) <= 256
        and 3 <= data.shape[1] <= 2048
        and 64 * len(data) * math.comb(data.shape[1], 2) < 1024**3
    ):
        raise ValueError("choose a smaller benchmark or at least three directions")
    return data.contiguous().double()


def seconds(fn, arr, cycles):
    tic = time.perf_counter_ns()
    for _ in range(cycles):
        value = fn(arr)
    return (time.perf_counter_ns() - tic) * 1.0e-9 / cycles, value


def compare(data, repeats, include_compiled):
    if type(repeats) is not int or not 1 <= repeats <= 31:
        raise ValueError("invalid repeat count")
    a = data.numpy()
    proof = strongest(data, limit=3)
    if not proof.stats["exact"]:
        raise ValueError("inconclusive search, reduce trial size")
    target = proof.lower

    def check(v):
        if v != target:
            raise AssertionError((v, target))

    def search(x):
        return strongest(torch.from_numpy(x), limit=3).lower

    methods = dict(packed=search, exhaustive=exhaustive)
    if include_compiled:
        methods["fused"], methods["bounded"] = compiled()
        if len(data) <= 63:
            methods["bits"] = lambda x: (
                strongest(torch.from_numpy(x), limit=3, engine="numba").lower
            )
    results = {}
    for key, run in methods.items():
        initial, v = seconds(run, a, 1)
        check(v)
        elapsed, v = seconds(run, a, 1)
        check(v)
        cycles = max(1, min(512, round(0.05 / max(elapsed, 1.0e-10))))
        results[key] = dict(first=initial, confirm=elapsed, per_repeat=cycles, times=[])
    for i in range(repeats):
        items = list(methods.items())
        for k, run in items[i % len(items) :] + items[: i % len(items)]:
            r = results[k]
            elapsed, v = seconds(run, a, r["per_repeat"])
            check(v)
            r["times"].append(elapsed)
    for z in results.values():
        z["median"] = statistics.median(z["times"])
    ref = results.get("bits", results["packed"])
    for z in results.values():
        z["ratio"] = z["median"] / ref["median"]
        z["conservative"] = min(z["times"]) / max(ref["times"])
    return dict(
        reference="bits" if "bits" in results else "packed",
        rows=len(data),
        columns=data.size(1),
        triplets=math.comb(data.size(1), 3),
        optimum=target,
        witness=proof.chosen,
        proof=proof.stats,
        timing=results,
        repeats=repeats,
        threads=torch.get_num_threads(),
        platform=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gaps", type=Path)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--rows", type=int, default=15)
    p.add_argument("--seed", type=int, default=78246)
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = source(args.gaps, args.size, args.rows, args.seed)
    record = compare(data, args.repeats, args.compiled)
    record.update(mode="file" if args.gaps else "synthetic", seed=None if args.gaps else args.seed)
    text = json.dumps(record, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    print(text)
