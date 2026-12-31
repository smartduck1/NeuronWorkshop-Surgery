"""Search a calibrated blend across a fixed grid and the entire segment.

Compares a loop compiled with Numba, a logarithmic lookup, and the
continuous bound with two neighbor queries on the grid. The first
compiled call includes JIT cost. Every path uses identical endpoint
projections. Transformer runs, disk access and projection are outside
the timing. The grid checks do not expand the nuisance product.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.blend_bound import Path as Blend
from neuronkit.blend_index import Index


def compiled():
    from numba import njit

    @njit(fastmath=False)
    def value(z, edges, t):
        low = 0.0
        high = 0.0
        for j in range(6):
            lo = np.inf
            hi = -np.inf
            for i in range(edges[j], edges[j + 1]):
                x = z[0, i] + z[1, i] * t
                if x < lo:
                    lo = x
                if x > hi:
                    hi = x
            if j == 0:
                low = lo
            elif j == 1:
                high = hi
            elif j <= 3:
                low += lo
                high += hi
            elif j == 4:
                low = min(low, lo)
            else:
                high = max(high, hi)
        return low - high

    @njit(fastmath=False)
    def search(z, edges, count, full):
        left = 0
        right = count
        if not full:
            # Compare neighboring gaps. A discrete concave sequence
            # cannot descend and later return to a larger value.
            while right - left > 3:
                mid = (left + right) // 2
                if value(z, edges, mid / count) < value(z, edges, (mid + 1) / count):
                    left = mid + 1
                else:
                    right = mid
        best = -np.inf
        index = -1
        for i in range(left, right + 1):
            score = value(z, edges, i / count)
            if score > best:
                index = i
                best = score
        return best, index

    return search


def inputs(tables, pair):
    def get(key):
        v = tables[key]
        return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)

    x, a, b, h = [
        np.asarray(get(s)[:, list(pair)], dtype=np.float64)
        for s in ("anchors", "d1", "d2", "guard")
    ]
    y = get("row")
    z = get("classes")
    p = Blend(x, y, [a, b], guard=(h, z))
    pieces = x[y], x[~y], a, b, h[z], h[~z]
    edge = np.cumsum([0] + [len(v) for v in pieces], dtype=np.int64)
    array = np.concatenate(pieces, axis=0).T.copy()
    array[1] -= array[0]
    return p, array, edge


def bench(tables, *, pair=(0, 1), count=8192, repeats=5):
    if not (
        type(count) is int
        and 1 <= count <= 10000000
        and type(repeats) is int
        and 1 <= repeats <= 31
        and len(pair) == 2
        and pair[0] != pair[1]
        and min(pair) >= 0
    ):
        raise ValueError("specify distinct columns and a bounded grid")
    s = time.perf_counter()
    p, data, edge = inputs(tables, pair)
    setup = time.perf_counter() - s
    fn = compiled()
    t = time.perf_counter()
    active = Index(p)
    index_seconds = time.perf_counter() - t

    def indexed(check=True, engine="numba", create=False):
        table = Index(p) if create else active
        result = table.best(count, engine=engine, check=check)
        return result.gap, result.index

    def continuous():
        best = p.maximize(tolerance=1.0e-14)
        u = best.sample.mix * count
        i, j = math.floor(u), math.ceil(u)
        a = p.at(i / count)
        b = p.at(j / count)
        return (a.gap, i) if a.gap >= b.gap else (b.gap, j)

    methods = {
        "full": lambda: fn(data, edge, count, True),
        "binary": lambda: fn(data, edge, count, False),
        "continuous": continuous,
        "index_checked": indexed,
        "index_scan": lambda: indexed(False),
        "index_build": lambda: indexed(create=True),
        "array_checked": lambda: indexed(engine="numpy"),
    }

    def trial(name, repeat):
        f = methods[name]
        tic = time.perf_counter_ns()
        for _ in range(repeat):
            answer = f()
        return (time.perf_counter_ns() - tic) * 1.0e-9 / repeat, answer

    result = {}

    def check(v):
        if not (
            0 <= v[1] <= count
            and math.isclose(expected, v[0], abs_tol=1.0e-10, rel_tol=1.0e-10)
            and math.isclose(expected, p.at(v[1] / count).gap, abs_tol=1.0e-10, rel_tol=1.0e-10)
        ):
            raise AssertionError("different discrete solution")

    for name in methods:
        first, v = trial(name, 1)
        if name == "full":
            expected = v[0]
        check(v)
        warm, v = trial(name, 1)
        check(v)
        result[name] = dict(
            first=first,
            warmup=warm,
            steps=min(5000, max(1, int(0.08 / max(warm, 1.0e-10)))),
            score=v[0],
            index=v[1],
            runs=[],
        )
    keys = list(methods)
    for j in range(repeats):
        k = j % len(keys)
        for name in keys[k:] + keys[:k]:
            r = result[name]
            elapsed, v = trial(name, r["steps"])
            check(v)
            r["runs"].append(elapsed)
    for v in result.values():
        v["median"] = statistics.median(v["runs"])
        v["relative"] = statistics.median(result["full"]["runs"]) / v["median"]
        v["lower"] = min(result["full"]["runs"]) / max(v["runs"])
    b = p.maximize()
    if b.ceiling + 1.0e-10 < expected:
        raise AssertionError("bound below grid result")
    return dict(
        verified=True,
        initialization=setup,
        index_seconds=index_seconds,
        original=active.original,
        retained=active.retained,
        bytes=active.bytes,
        axis_sizes=np.diff(edge).tolist(),
        pair=list(pair),
        candidates=count + 1,
        maximum=b.record(),
        costs=result,
        repeats=repeats,
        platform=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--pair", type=int, nargs=2, default=(0, 1))
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    if opt.data:
        from safetensors.torch import load_file

        records = load_file(opt.data)
    else:
        rng = np.random.default_rng(651)
        y = np.arange(4096) % 2 == 0
        w = np.arange(512) % 2 == 0
        z = rng.normal(size=(len(y), 2))
        z[y] += 10.0
        h = rng.normal(size=(len(w), 2))
        h[w] += 8.0
        records = dict(
            anchors=z,
            row=y,
            d1=0.1 * rng.normal(size=(256, 2)),
            d2=0.1 * rng.normal(size=(512, 2)),
            guard=h,
            classes=w,
        )
    record = bench(records, pair=opt.pair, count=opt.steps, repeats=opt.repeats)
    record["source"] = "provided" if opt.data else "synthetic"
    text = json.dumps(record, indent=2, allow_nan=False)
    if opt.out:
        with opt.out.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    print(text)
