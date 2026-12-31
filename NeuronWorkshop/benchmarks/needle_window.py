"""Continuous radius and preference sweeps. Include both strong baselines.

Time a new query once at each of several settings drawn *after* building
the search structure. Validate the returned list against both an exhaustive
compiled scan and a sorted fresh search. Do not count one-time compilation,
setup or loading as part of warm query latency. Report those separately.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from statistics import median
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.needle import Finder
from neuronkit.needle_index import Index
from neuronkit.needle_window import compile_window


def compiler():
    # Use the independent reference in the same directory.
    spec = importlib.util.spec_from_file_location(
        "bench_cells", Path(__file__).with_name("needle.py")
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    return package.baseline()


def report(
    weight,
    factors,
    *,
    seed=293114,
    steps=11,
    targets=(1, 2, 4, 8),
    size=8,
    low=0.015,
    high=0.025,
    drift=0.1,
    clear=0.1,
    random=False,
    out=256,
    features=512,
    cases=200,
):
    rng = np.random.default_rng(seed)
    t = time.perf_counter
    t0 = t()
    if weight is not None:
        from safetensors.torch import load_file

        w = load_file(weight)["weight"]
        v = load_file(factors)
        a, b, g = v["out"], v["input"], v["gap"]
    else:

        def z(*shape):
            return torch.from_numpy(rng.normal(size=shape).astype("e"))

        w = z(out, features) * 0.02
        a = z(cases, out) * 5.0
        b = z(cases, features) * 0.1
        g = torch.from_numpy(rng.uniform(0.1, 3.0, size=cases))
    assert len(g) >= max(targets) > 0 and steps >= 3 and 0.0 <= drift < 1.0
    ids = rng.permutation(len(g)).tolist() if random else g.argsort().tolist()
    slack = g.double() * clear
    t1 = t()
    bank = Finder(w, a, b, slack)
    t2 = t()
    fast = Index(bank, radius_limit=high)
    t3 = t()
    fast.rank([0], radius=low)
    t4 = t()
    arrays = [s.float().numpy() for s in (w, a, b)]
    vals = np.arange(65536, dtype=np.uint16).view("e")
    grid = np.unique(vals[np.isfinite(vals)]).astype("d")
    t5 = t()
    reference = compiler()
    reference(
        *[q[:4, :4].copy() for q in arrays],
        slack[:4].numpy(),
        np.array([0]),
        float(high),
        size,
        grid,
        np.ones(1),
    )
    t6 = t()
    compile_window(fast, [0], [low, high], k=2, max_cells=2**25)
    t7 = t()
    print(
        "shape",
        list(w.shape),
        "n",
        len(a),
        "remaining",
        fast.guard_rows,
        "setup & compile",
        [round(s, 3) for s in [t2 - t1, t3 - t2, t4 - t3, t6 - t5, t7 - t6]],
        flush=True,
    )
    studies = []
    for count in targets:
        names = ids[:count]
        keys = np.array(names)
        start = t()
        window = compile_window(
            fast,
            names,
            [low, high],
            priorities=[(1.0 - drift, 1.0 + drift)] * count,
            k=size,
            max_keep=262144,
            max_cells=2**25,
        )
        prepare = (t() - start) * 1000.0
        queries = [(low, [1.0 - drift] * count), (high, [1.0 + drift] * count)]
        queries.extend(
            (float(rng.uniform(low, high)), rng.uniform(1.0 - drift, 1.0 + drift, count).tolist())
            for _ in range(steps - 2)
        )
        times = [[], [], []]
        for j, (r, pr) in enumerate(queries):
            p = np.array(pr)
            answers = [None] * 3
            calls = [
                lambda: reference(*arrays, slack.numpy(), keys, r, size, grid, p),
                lambda: fast.rank(names, radius=r, importance=pr, k=size, max_cells=2**25),
                lambda: window.rank(r, pr),
            ]
            for h in [(j + m) % 3 for m in range(3)]:
                at = time.perf_counter_ns()
                answers[h] = calls[h]()
                times[h].append((time.perf_counter_ns() - at) / 1.0e6)
            full, scan, best = answers
            exact = [
                (int(i), int(j), float(v), float(gain))
                for i, j, v, gain in zip(*full[:4])
                if gain > 0.0
            ]
            got = [(s.row, s.column, s.value, s.gain) for s in best]
            assert scan.certified and scan.choices == best and got == exact, (count, r, got, exact)
            for s in best:
                assert (bank.score(s) >= -slack).all()
        f, e, c = [median(z) for z in times]
        print(
            "panel",
            count,
            "kept",
            window.retained,
            "tested",
            window.examined,
            "ms",
            *[round(z, 5) for z in (f, e, c)],
            "speed",
            round(f / c, 2),
            round(e / c, 2),
            "prepare ms",
            round(prepare, 3),
            flush=True,
        )
        studies.append(
            dict(
                count=count,
                ids=names,
                full=times[0],
                sorted=times[1],
                compiled=times[2],
                full_ratio=f / c,
                sorted_ratio=e / c,
                exact=len(queries),
                prepare_ms=prepare,
                cases=window.retained,
                bytes=window.bytes,
                checked=window.examined,
                eligible=window.eligible,
                floor=window.floor,
                coordinates=w.numel(),
            )
        )
    return dict(
        studies=studies,
        seed=seed,
        steps=steps,
        k=size,
        n=len(g),
        out=len(w),
        width=w.shape[1],
        random=random,
        low=low,
        high=high,
        drift=drift,
        slack=clear,
        finder=t2 - t1,
        index=t3 - t2,
        load=t1 - t0,
        sorted_first=t4 - t3,
        full_convert=t5 - t4,
        full_first=t6 - t5,
        window_first=t7 - t6,
        guards=fast.guard_rows,
        snapshot=bank.bytes,
        index_estimated=fast.estimated_bytes,
        source="local" if weight else "generated",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight")
    parser.add_argument("--factors")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--write", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", type=int, default=[1, 2, 4, 8])
    for k, v in dict(
        seed=293114,
        steps=11,
        size=8,
        low=0.015,
        high=0.025,
        drift=0.1,
        clear=0.1,
        out=256,
        features=512,
        cases=200,
    ).items():
        parser.add_argument("--" + k, type=type(v), default=v)
    options = vars(parser.parse_args())
    path = options.pop("write")
    if bool(options["weight"]) != bool(options["factors"]):
        parser.error("supply both files")
    if path.exists():
        parser.error("destination exists")
    outcome = report(**options)
    with path.open("x", encoding="utf8") as stream:
        json.dump(outcome, stream, allow_nan=False, indent=1)
