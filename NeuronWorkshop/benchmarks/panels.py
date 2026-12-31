"""Time retained-answer accounting only. No language model inference.

Options include a recorded -1/0/1 int8 or boolean NPZ with baseline and
candidate arrays shaped [runs,cases]. No allow_pickle option. Warm paths
reuse case IDs, grades or both. Excludes I/O from all methods.
"""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from wsp_tools.wsp_panels import Panel, Guard


def reference(folder):
    files = folder.resolve() / "wsp_tools"
    text = files / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "panel_reference", text, submodule_search_locations=[str(files)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    from panel_reference.wsp_schedules import survival

    return survival, hashlib.sha256((files / "wsp_schedules.py").read_bytes()).hexdigest()


def duration(fn, count, reps):
    values = []
    for _ in range(reps):
        start = perf_counter_ns()
        for _ in range(count):
            fn()
        values.append((perf_counter_ns() - start) / count * 1e-6)
    return dict(trials=values, median_ms=median(values), batch=count)


def run(old, src, reps, n, r):
    a, b = None, None
    if src:
        with np.load(src, allow_pickle=False) as z:
            a, b = z["baseline"], z["candidate"]
        r, n = a.shape
    else:
        gen = np.random.default_rng(144891)
        vals = gen.random(size=(1, n))
        a = np.repeat(vals < 0.893, r, axis=0)
        b = a.copy()
        b[:, gen.integers(0, n, size=max(2, n // 18))] = True
        a ^= gen.random(size=(r, n)) < 0.005
        b ^= gen.random(size=(r, n)) < 0.005
    base, hash_id = reference(old)
    panel = Panel(
        tuple(f"case{i:06d}" for i in range(n)), tuple(f"run{i:04d}" for i in range(r)), "grade-v1"
    )

    def pack(v):
        return panel.from_array(v, cases=panel.cases, runs=panel.runs)

    x, y = map(pack, (a, b))
    u, v = x.mapping(), y.mapping()
    engine = Guard(x)

    def via_dict():
        frame0 = panel.pack(u)
        frame1 = panel.pack(v)
        return Guard(frame0).explain(frame1)

    def via_array():
        return Guard(pack(a)).explain(pack(b))

    def direct():
        ao, bo = a == 1, b == 1
        known = ao.any(0)
        stable = ao.all(0)
        after = bo.all(0)
        pending = (a < 0).any(0) | (b < 0).any(0)
        missing = known & ~after
        return dict(
            missing=int(missing.sum()),
            pending=int(pending.sum()),
            after_all=int(after.sum()),
            consistent_losses=int((stable & ~after).sum()),
            clear=not (missing.any() or pending.any()),
            gains=int((after & ~(known | pending)).sum()),
            stabilized=int((known & after & ~stable).sum()),
            intermittent=int((bo.any(0) & (b == 0).any(0)).sum()),
        )

    def full():
        return base(u, v)

    result = full()
    old_hash = result.pop("identity")
    if any(f() != result for f in (lambda: engine.explain(y), via_dict, via_array)):
        raise AssertionError("different outcome")
    counts = engine.screen(y).counts()
    if direct() != counts:
        raise AssertionError("packed tally differs from array reductions")

    def digest_check():
        return hashlib.sha256(x.encode() + y.encode()).hexdigest()

    def hashed():
        return engine.explain(y), digest_check()

    def array_hashed():
        px, py = map(pack, (a, b))
        return Guard(px).explain(py), hashlib.sha256(px.encode() + py.encode()).hexdigest()

    plans = {
        "mapping_complete_and_hash": (full, 1),
        "same_mapping": (via_dict, 1),
        "dense_two_panels": (via_array, 8),
        "prepared_details": (lambda: engine.explain(y), 12),
        "prepared_encode_and_hash": (hashed, 1),
        "dense_encode_and_hash": (array_hashed, 1),
        "prepared_counts": (lambda: engine.screen(y).counts(), 1000),
        "numpy_counts": (direct, 50),
        "candidate_array_counts": (lambda: engine.screen(pack(b)).counts(), 200),
        "both_arrays_counts": (lambda: Guard(pack(a)).screen(pack(b)).counts(), 100),
    }
    values = {}
    for k, (f, c) in plans.items():
        f()
        dt = duration(f, c, reps)
        values[k] = dt
        dt["relative_to_full_mapping"] = (
            values["mapping_complete_and_hash"]["median_ms"] / dt["median_ms"]
        )
        print(k, round(dt["median_ms"], 6), round(dt["relative_to_full_mapping"], 2), flush=True)
    return dict(
        n=n,
        schedules=r,
        stored=len(y.encode()),
        checks=counts,
        matched=True,
        timings=values,
        source=hash_id,
        previous=old_hash,
        observation="Only prepared/dense details with digest include identity checks. Counts exclude reconstruction and identity hash. Never time as end-to-end.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--cases", type=int, default=5928)
    p.add_argument("--runs", type=int, default=8)
    a = p.parse_args()
    data = run(a.old, a.input, a.repeats, a.cases, a.runs)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=1, allow_nan=False)
