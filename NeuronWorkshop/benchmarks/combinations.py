"""Measure exhaustive attribution on already graded synthetic binary outcomes.

Same deliverable per method. Return two per-case minimal-set matrices and
Shapley values of total correct cases. No generation or grading is timed.
This workload has no published 206 equivalent. Include a dense baseline.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from math import comb
import time, json, sys, statistics, platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from neuronkit.coalition import design, explain
from wsp_tools.wsp_panels import Panel
from wsp_tools.wsp_combinations import Combinations


def scalar(plan, tests):
    k = len(plan.names)
    lookup = {v: 1 << i for i, v in enumerate(plan.names)}
    gain = np.zeros_like(tests)
    harm = np.zeros_like(tests)
    values = np.zeros(k)
    yes, no = (1, 1.0), (0, -1.0)
    for i, row in enumerate(tests.T):
        t = explain(plan, dict(enumerate(yes if v else no for v in row)), focus=1)
        for kind, v in (("triggers", gain), ("rescues", harm)):
            for subset in t[kind]:
                v[sum(lookup[a] for a in subset), i] = True
        values += np.fromiter(t["shapley_margin"].values(), dtype=float) * 0.5
    return gain, harm, values


def dense(plan, tests):
    k = len(plan.names)

    def first(hits):
        lower = np.zeros_like(hits)
        for i in range(k):
            shape = (-1, 2, 1 << i, hits.shape[1])
            a = lower.reshape(shape)
            b = hits.reshape(shape)
            a[:, 1] |= b[:, 0] | a[:, 0]
        return hits & ~lower

    y = tests.sum(1, dtype=np.int64)
    # Shapley effects of the aggregate are linear in counts.
    weights = np.array([1 / (k * comb(k - 1, i)) for i in range(k)])
    counts = np.array([j.bit_count() for j in plan.masks])
    index = np.arange(len(y))
    values = []
    for i in range(k):
        j = index[index & (1 << i) == 0]
        values.append(np.dot(weights[counts[j]], (y[j | (1 << i)] - y[j])))
    return first(tests), first(~tests[::-1]), np.asarray(values)


def prepare(plan, tests):
    cases = tuple(map(str, range(tests.shape[1])))
    p = Panel(cases, ("single",), "binary-1")
    from wsp_tools.wsp_panels import Frame

    data = np.packbits(tests, axis=1, bitorder="little")
    frames = {
        i: Frame(p, (int.from_bytes(r.tobytes(), "little"),), (0,)) for i, r in enumerate(data)
    }
    return Combinations(plan.names, frames, budget=len(data))


def packed(cube):
    def matrix(y):
        p = cube.panel
        data = b"".join(k.to_bytes(p.size, "little") for k in y.confirmed)
        bits = np.frombuffer(data, np.uint8).reshape(len(y.confirmed), p.size)
        return np.unpackbits(bits, axis=1, count=len(p.cases), bitorder="little").view(bool)

    a = matrix(cube.minimal())
    b = matrix(cube.minimal(target="fail", removed=True))
    return a, b, np.array([r["value"] for r in cube.effects()["effects"]])


def run(args):
    g = np.random.default_rng(args.seed)
    plan = design([f"edit{i}" for i in range(args.edits)], budget=1 << args.edits, exhaustive=True)
    raw = g.integers(0, 256, size=(len(plan.masks), args.cases), dtype=np.uint8)
    test = raw < np.where(raw[0] < 128, 64, 202)
    del raw
    t = time.perf_counter_ns()
    cube = prepare(plan, test)
    prep = (time.perf_counter_ns() - t) * 1e-6
    reference = dense(plan, test)
    methods = dict(
        dense=lambda: dense(plan, test),
        warm=lambda: packed(cube),
        cold=lambda: packed(prepare(plan, test)),
    )
    if not args.no_scalar:
        methods["scalar"] = lambda: scalar(plan, test)
    times = []
    order = list(methods)
    for i in range(args.warmup + args.repeats):
        ms = {}
        for k in order:
            t = time.perf_counter_ns()
            a, b, c = methods[k]()
            ms[k] = (time.perf_counter_ns() - t) * 1e-6
            if not (
                np.array_equal(a, reference[0])
                and np.array_equal(b, reference[1])
                and np.allclose(c, reference[2], rtol=1e-10, atol=1e-8)
            ):
                raise ValueError(f"{k} mismatch")
            del a, b, c
        print(i, ms, flush=True)
        times.append(ms)
        order = order[1:] + order[:1]
    measured = times[args.warmup :]
    typical = {k: statistics.median(v[k] for v in measured) for k in methods}
    return dict(
        kind="synthetic graded cases",
        edits=args.edits,
        cases=args.cases,
        seed=args.seed,
        equal=True,
        python=platform.python_version(),
        numpy=np.__version__,
        masks=len(plan.masks),
        first_prepare_ms=prep,
        first=times[0],
        warmup=args.warmup,
        times_ms=measured,
        median_ms=typical,
        ratios={
            m: {k: typical[m] / typical[k] for k in ("warm", "cold")}
            for m in ("scalar", "dense")
            if m in methods
        },
        conservative={
            m: {
                k: min(y[m] for y in measured) / max(y[k] for y in measured)
                for k in ("warm", "cold")
            }
            for m in ("scalar", "dense")
            if m in methods
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    for k, v in dict(edits=6, cases=1024, repeats=5, warmup=1, seed=479132).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--no-scalar", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists()
        or args.repeats < 1
        or args.warmup < 0
        or not 1 <= args.edits <= 16
        or args.cases < 1
        or args.cases * (1 << args.edits) > 128 * 1024**2
    ):
        raise ValueError("invalid study size or existing output")
    result = run(args)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("ratios", result["ratios"])


if __name__ == "__main__":
    main()
