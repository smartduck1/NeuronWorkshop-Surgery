"""Compare a dense vectorized grid with an interval sweep on the same margins.

Requires PyTorch. Supply --input PATH for a local safetensors bundle with
fields start, end, truth, group and margin, or use generated controls. Does
not generate new model outputs. Includes interval construction each time.
"""

import argparse
from pathlib import Path
import sys, time, statistics, json, platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from neuronkit.frontier import windows, grid


def panel(count, classes, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(count, classes, generator=g, dtype=torch.float64)
    z = torch.randn(count, classes, generator=g, dtype=torch.float64)
    q = 0.8 * x + 0.30 * z
    y = x.argmax(1)
    y[::7] = q[::7].argmax(1)
    return dict(
        start=x,
        end=q,
        truth=y,
        group=torch.arange(count) // 4,
        margin=torch.full((count,), 0.01, dtype=torch.float64),
    )


def dense(t, levels, chunk):
    x, z, y, g, m = [t[k] for k in ("start", "end", "truth", "group", "margin")]
    n, c = x.shape
    labs, ids = g.unique(sorted=True, return_inverse=True)
    records = []
    for a in levels.split(chunk):
        # Compute all classes and the largest non-target competitor.
        scores = torch.lerp(x, z, a[:, None, None])
        indices = y[None, :, None].expand(len(a), -1, -1)
        gold = scores.gather(2, indices).squeeze(2)
        scores.scatter_(2, indices, -torch.inf)
        hits = gold - scores.amax(2) >= m
        complete = torch.ones(len(a), len(labs), dtype=torch.bool)
        complete.scatter_reduce_(1, ids.expand(len(a), -1), hits, "amin")
        records.append(complete.sum(1))
    return torch.cat(records)


def sweep(t, levels, engine):
    if engine == "histogram":
        return grid(**t, strengths=levels, engine="numba")
    return windows(**t, engine=engine).counts(levels)


def compiled_dense(t, levels):
    """Multithreaded direct grid with early exits on a failing rival or row."""
    import numba
    import numpy as np

    numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, torch.get_num_threads()))

    @numba.njit(fastmath=False, parallel=True, cache=False)
    def calculate(x, z, y, g, m, targets):
        counts = np.empty(len(targets), np.int64)
        n, c = x.shape
        for h in numba.prange(len(targets)):
            t = targets[h]
            passed = 0
            good = True
            for i in range(n):
                if i and g[i] != g[i - 1]:
                    passed += good
                    good = True
                if not good:
                    continue
                k = y[i]
                ref = (
                    x[i, k] + t * (z[i, k] - x[i, k])
                    if t < 0.5
                    else z[i, k] - (1.0 - t) * (z[i, k] - x[i, k])
                )
                for j in range(c):
                    if j == k:
                        continue
                    score = (
                        x[i, j] + t * (z[i, j] - x[i, j])
                        if t < 0.5
                        else z[i, j] - (1.0 - t) * (z[i, j] - x[i, j])
                    )
                    if ref - score < m[i]:
                        good = False
                        break
            counts[h] = passed + good
        return counts

    def compute():
        values = [t[k] for k in ("start", "end", "truth", "group", "margin")]
        g = values[3]
        if not bool((g[1:] >= g[:-1]).all()):
            order = torch.argsort(g, stable=True)
            values = [v[order] for v in values]
        result = calculate(*(v.detach().contiguous().numpy() for v in values), levels.numpy())
        return torch.from_numpy(result)

    return compute, numba.__version__, numba.get_num_threads()


def bench(t, levels, cfg):
    runs = []
    allruns = []
    extras = {}
    methods = dict(
        dense=lambda: dense(t, levels, cfg.chunk), sweep=lambda: sweep(t, levels, cfg.engine)
    )
    if cfg.compiled:
        windows(**t)
        fn, extras["numba"], extras["compiled_threads"] = compiled_dense(t, levels)
        methods["early"] = fn
    keys = list(methods)
    for i in range(cfg.repeats + cfg.warmup):
        order = i % len(keys)
        methods = {k: methods[k] for k in keys[order:] + keys[:order]}
        ms = {}
        items = {}
        for k, fn in methods.items():
            t0 = time.perf_counter_ns()
            items[k] = fn()
            ms[k] = (time.perf_counter_ns() - t0) / 1.0e6
        if not all(torch.equal(items["dense"], v) for v in items.values()):
            raise ValueError("grid and events disagree")
        print("repeat", i, ms, flush=True)
        allruns.append(ms)
        if i >= cfg.warmup:
            runs.append(ms)
    d = [v["dense"] for v in runs]
    s = [v["sweep"] for v in runs]
    if cfg.compiled:
        early = [v["early"] for v in runs]
        extras.update(
            early_ms=statistics.median(early),
            vs_early=statistics.median(early) / statistics.median(s),
            conservative_vs_early=min(early) / max(s),
        )
    return dict(
        **extras,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        source="local" if cfg.input else "synthetic",
        seed=cfg.seed,
        classes=t["start"].size(1),
        rows=len(t["truth"]),
        groups=len(t["group"].unique()),
        chunk=cfg.chunk,
        levels=len(levels),
        warmup=cfg.warmup,
        times_ms=runs,
        first_ms=allruns[0],
        engine=cfg.engine,
        peak=int(items["dense"].max()),
        low=int(items["dense"].min()),
        differences=0,
        dense_ms=statistics.median(d),
        sweep_ms=statistics.median(s),
        ratio=statistics.median(d) / statistics.median(s),
        conservative=min(d) / max(s),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument(
        "--compiled",
        action="store_true",
        help="also compare a parallel early-exit grid using Numba",
    )
    p.add_argument("--engine", choices=["torch", "numba", "histogram"], default="torch")
    for k, v in dict(
        seed=729191, levels=4097, count=2048, classes=14, repeats=3, warmup=1, chunk=24
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    cfg = p.parse_args()
    if cfg.input:
        from safetensors.torch import load_file

        t = load_file(cfg.input)
    else:
        t = panel(cfg.count, cfg.classes, cfg.seed)
    if min(cfg.repeats, cfg.levels, cfg.chunk) < 1 or cfg.warmup < 0 or cfg.output.exists():
        raise ValueError("bad settings or existing output")
    if t["start"].dtype != torch.float64 or t["end"].dtype != torch.float64:
        raise ValueError("supply float64 scores")
    levels = torch.linspace(0, 1, cfg.levels, dtype=torch.float64)
    result = bench(t, levels, cfg)
    with cfg.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=1)
    print(
        "speed",
        result["ratio"],
        "conservative",
        result["conservative"],
        "compiled",
        result.get("vs_early"),
    )


if __name__ == "__main__":
    main()
