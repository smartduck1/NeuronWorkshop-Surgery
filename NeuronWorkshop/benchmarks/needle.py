"""Top-k multi-objective connection search. Synthetic or local half weights.

Compare with an independent compiled row-major scan of *every* cell.
The reference prunes guards by the incumbent gain before and during
verification. Costs of loading, compiling, preparing copies and repeated
queries are separated. Input and target gradients are supplied, never
acquired in this timing. Only the frozen derivative problem is scored.
"""

from pathlib import Path
from dataclasses import asdict
from statistics import median
import argparse, json, sys, time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.needle import Finder
from neuronkit.needle_index import Index


def baseline():
    from numba import njit

    @njit(fastmath=False)
    def all_cells(w, aa, bb, slack, ids, radius, k, levels, priorities):
        d, c = w.shape
        g = np.zeros(k, np.float64)
        columns = np.full(k, -1, np.int64)
        rows = np.full(k, -1, np.int64)
        values = np.zeros(k, np.float64)
        inspect = 0
        calls = 0
        for i in range(d):
            for j in range(c):
                p = float(np.float64(aa[ids[0], i]) * priorities[0] * np.float64(bb[ids[0], j]))
                step = 1.0 if p > 0 else -1.0
                best = abs(p)
                if best * radius <= g[-1]:
                    continue
                for l in range(1, len(ids)):
                    ix = ids[l]
                    best = min(
                        best, np.float64(aa[ix, i]) * priorities[l] * np.float64(bb[ix, j]) * step
                    )
                    if best * radius <= g[-1]:
                        break
                if best * radius <= g[-1]:
                    continue
                inspect += 1
                cap = radius
                for h in range(len(aa)):
                    calls += 1
                    factor = -np.float64(aa[h, i]) * np.float64(bb[h, j]) * step
                    if factor > 0.0:
                        value = slack[h] / factor
                        if factor * min(radius, value) > slack[h]:
                            value = np.nextafter(value, 0.0)
                        cap = min(cap, value)
                        if best * cap <= g[-1]:
                            break
                if best * cap <= g[-1]:
                    continue
                origin = np.float64(w[i, j]) * step
                endpoint = origin + cap
                if endpoint - origin > cap:
                    endpoint = np.nextafter(endpoint, -np.inf)
                pos = np.searchsorted(levels, endpoint, side="right") - 1
                delta = levels[pos] - origin
                gain = delta * best
                if gain <= g[-1]:
                    continue
                r = k - 1
                while r > 0 and gain > g[r - 1]:
                    rows[r] = rows[r - 1]
                    columns[r] = columns[r - 1]
                    values[r] = values[r - 1]
                    g[r] = g[r - 1]
                    r -= 1
                rows[r] = i
                columns[r] = j
                values[r] = levels[pos] * step
                g[r] = gain
        return rows, columns, values, g, inspect, calls

    return all_cells


def report(
    source,
    path,
    targets,
    *,
    cases=192,
    out=128,
    features=256,
    k=8,
    radius=0.02,
    steps=5,
    tile=12,
    budget=131072,
    clear=0.1,
    seed=884481,
    indexed=False,
    axis="output",
):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    if source:
        from safetensors.torch import load_file

        v = load_file(source)
        w = load_file(path)["weight"]
        a, b = v["out"], v["input"]
        gap = v["gap"]
    else:

        def draw(*shape):
            return torch.from_numpy(rng.normal(0, 1.0, shape).astype("e"))

        w = draw(out, features) * 0.02
        a = draw(cases, out) * 5.0
        b = draw(cases, features) * 0.1
        gap = torch.from_numpy(rng.uniform(0.02, 2.0, cases).astype("f"))
    assert all(z.dtype == torch.float16 for z in (w, a, b))
    idx = gap.argsort().tolist()
    g = gap.double() * clear
    t1 = time.perf_counter()
    bank = Finder(w, a, b, g)
    t2 = time.perf_counter()
    arrays = [v.float().numpy() for v in (w, a, b)]
    levels = np.arange(2**16, dtype=np.uint16).view("e")
    levels = np.unique(levels[np.isfinite(levels)]).astype("d")
    t3 = time.perf_counter()
    check = baseline()
    check(
        *[x[:4, :4].copy() for x in arrays],
        g[:4].numpy(),
        np.array([0]),
        float(radius),
        k,
        levels,
        np.ones(1),
    )
    t4 = time.perf_counter()
    print(
        "shape",
        tuple(w.shape),
        "cases",
        len(a),
        "copy",
        round(t2 - t1, 4),
        "compile",
        round(t4 - t3, 2),
        flush=True,
    )
    engine = Index(bank, radius_limit=radius) if indexed else None
    t5 = time.perf_counter()
    if indexed:
        engine.rank([0], radius=radius, k=k, max_cells=budget, axis=axis)
    t6 = time.perf_counter()
    studies = []
    for n in targets:
        ids = idx[:n]

        def full():
            return check(
                *arrays, g.numpy(), np.array(ids), float(radius), k, levels, np.ones(len(ids))
            )

        def search():
            if indexed:
                return engine.rank(ids, radius=radius, k=k, max_cells=budget, axis=axis)
            return bank.rank(ids, radius=radius, k=k, tile=tile, max_cells=budget, max_nodes=131072)

        def compare(x, y):
            ref = [(int(r), int(c), float(v), float(b)) for r, c, v, b in zip(*x[:4]) if b > 0.0]
            found = [(z.row, z.column, z.value, z.gain) for z in y.choices]
            if y.certified:
                assert found == ref, (found, ref)
            elif indexed:
                raise AssertionError(
                    "Increase the explicit pair budget to complete this timed comparison"
                )
            else:
                assert [z for z in ref if z[-1] > y.remaining] == [
                    z for z in found if z[-1] > y.remaining
                ]
            for item in y.choices:
                local = bank.score(item)
                assert (local >= -g).all() and float(local[ids].min()) == item.gain
            return found == ref

        starter = full()
        t = time.perf_counter_ns()
        q = search()
        first = (time.perf_counter_ns() - t) / 1.0e6
        ok = compare(starter, q)
        timings = [[], []]
        for j in range(steps):
            pair = [None, None]
            for h in (j % 2, 1 - j % 2):
                tic = time.perf_counter_ns()
                pair[h] = (full, search)[h]()
                timings[h].append((time.perf_counter_ns() - tic) / 1.0e6)
            compare(*pair)
        scale = median(timings[0]) / median(timings[1])
        result = dict(
            ids=ids,
            n=len(ids),
            exact=ok,
            certified=q.certified,
            unseen=getattr(q, "remaining", None),
            initial_ms=first,
            full_ms=timings[0],
            search_ms=timings[1],
            ratio=scale,
            scanned=w.numel(),
            aligned=getattr(q, "aligned", None),
            pairs=q.examined,
            guard_checked=getattr(q, "guarded", q.examined),
            blocks=getattr(q, "visited", None),
            scalar_checks=getattr(q, "scalar_checks", None),
            block_checks=getattr(q, "block_checks", None),
            full_candidates=int(starter[-2]),
            full_guard_checks=int(starter[-1]),
            choices=[asdict(z) for z in q.choices],
        )
        studies.append(result)
        print(
            "targets",
            n,
            "exact",
            ok,
            "complete",
            q.certified,
            "cells",
            q.examined,
            "of",
            w.numel(),
            "ms",
            *[round(median(t), 3) for t in timings],
            "ratio",
            round(scale, 2),
            flush=True,
        )
    return dict(
        shape=list(w.shape),
        n=len(a),
        k=k,
        radius=radius,
        slack_multiplier=clear,
        tile=tile,
        source="local" if source else "generated",
        steps=steps,
        seed=seed,
        load_s=t1 - start,
        copy_s=t2 - t1,
        baseline_format_s=t3 - t2,
        jit_s=t4 - t3,
        index_s=t5 - t4,
        index_jit_s=t6 - t5,
        axis=axis,
        index_guards=getattr(engine, "guard_rows", None),
        index_working_bytes=getattr(engine, "estimated_bytes", 0),
        indexed=indexed,
        bytes=bank.bytes,
        studies=studies,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--factors")
    p.add_argument("--weight")
    p.add_argument("--indexed", action="store_true")
    p.add_argument("--axis", default="output", choices=["output", "source"])
    p.add_argument("--targets", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--write", type=Path, required=True)
    for k, d in dict(
        cases=192, out=128, features=256, k=8, steps=5, tile=12, budget=131072, seed=884481
    ).items():
        p.add_argument("--" + k, type=int, default=d)
    p.add_argument("--radius", type=float, default=0.02)
    p.add_argument("--clear", type=float, default=0.1)
    args = vars(p.parse_args())
    write = args.pop("write")
    a = args.pop("factors")
    b = args.pop("weight")
    if not bool(a) == bool(b):
        p.error("Supply both weight and factors or neither")
    if write.exists():
        p.error("Output exists")
    outcome = report(a, b, **args)
    with write.open("x", encoding="utf8") as f:
        json.dump(outcome, f, indent=1, allow_nan=False)
