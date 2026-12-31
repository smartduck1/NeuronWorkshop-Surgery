"""Change individual fixed attention logits, including deletion of dominant keys.
Two independent full recomputation baselines. CPU, float64, no model download.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.attention import KeySweep


def make(a):
    gen = torch.Generator().manual_seed(a.seed)
    k = a.context
    n = a.edits
    if a.input:
        from safetensors.torch import load_file

        t = load_file(a.input)
        z = t["logits"].double().view(1, -1)
        v = t["values"].double()
        k = z.shape[1]
        if v.ndim != 2 or len(v) != k or k < 2 or not z.isfinite().all():
            raise ValueError(
                "expected one finite unmasked attention row and [keys, features] values"
            )
    else:
        z = torch.randn(1, k, dtype=torch.double, generator=gen) * 1.5
        v = torch.randn(k, a.width, dtype=torch.double, generator=gen)
    r = torch.zeros(n, dtype=torch.long)
    j = torch.randint(k, (n,), generator=gen)
    dominant = int(z.argmax())
    j[::8] = dominant
    if a.saturate:
        z[0, dominant] += 80
    score = z[0, j] + 8 * torch.randn(n, dtype=z.dtype, generator=gen)
    score[::5] = -torch.inf
    return z, v, r, j, score


def benchmark(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    z, v, rows, j, score = make(a)
    k, w = v.shape
    n = len(rows)
    b = min(a.block, n)
    if 8 * (k * w + k * b * 3 + 16 * n * w) > a.mib * 1024**2:
        raise ValueError("requested comparison exceeds tensor budget")

    def cached():
        return cache.evaluate(rows, j, score=score).values

    def serial():
        work = z[0].clone()
        result = []
        for idx, y in zip(j.tolist(), score.unbind()):
            work[idx] = y
            result.append(work.softmax(0) @ v)
            work[idx] = z[0, idx]
        return torch.stack(result)

    def batch():
        result = []
        for indices, y in zip(j.split(b), score.split(b)):
            work = z.expand(len(y), -1).clone()
            work.scatter_(1, indices[:, None], y[:, None])
            result.append(work.softmax(1) @ v)
        return torch.cat(result)

    which = dict(batch=batch, serial=serial, cached=cached)
    if a.no_serial:
        del which["serial"]
    stats = []
    times = {k: [] for k in [*which, "setup", "cold"]}
    for i in range(a.warmup + a.repeats):
        start = time.perf_counter()
        cache = KeySweep(z, v, max_bytes=a.mib * 1024**2)
        pre = time.perf_counter() - start
        out = {}
        sec = dict(setup=pre)
        order = list(which)
        shift = i % len(order)
        for key in order[shift:] + order[:shift]:
            nrep = a.loops if key == "cached" else 1
            after = time.perf_counter()
            for _ in range(nrep):
                out[key] = which[key]()
            sec[key] = (time.perf_counter() - after) / nrep
        sec["cold"] = pre + sec["cached"]
        error = {}
        for key, y in out.items():
            if key == "batch":
                continue
            gap = (y - out["batch"]).abs()
            torch.testing.assert_close(y, out["batch"], rtol=1.0e-10, atol=1.0e-11)
            error[key] = dict(
                maximum=float(gap.max()),
                rms=float(gap.square().mean().sqrt()),
                peak_disagreements=int((y.argmax(1) != out["batch"].argmax(1)).sum()),
            )
        print(i, sec, error)
        if i >= a.warmup:
            for key, t in sec.items():
                times[key].append(t)
            stats.append(error)
        cache = None
    med = {k: statistics.median(t) for k, t in times.items()}
    speed = {
        key: {
            method: dict(
                median=med[key] / med[method], conservative=min(times[key]) / max(times[method])
            )
            for method in ("cached", "cold")
        }
        for key in which
        if key != "cached"
    }
    report = dict(
        torch=str(torch.__version__),
        details="one fixed row, scores only, absolute replacements",
        shape=[k, w],
        edits=n,
        unique=int(j.unique().numel()),
        deletions=int(score.isneginf().sum()),
        peak_mass=float(z.softmax(1).max()),
        saturated=a.saturate,
        real=bool(a.input),
        block=b,
        seed=a.seed,
        threads=a.threads,
        loops=a.loops,
        repeats=a.repeats,
        warmup=a.warmup,
        times=times,
        medians=med,
        errors=stats,
        speed=speed,
    )
    print(speed)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    for name, value in dict(
        seed=6930721,
        context=256,
        width=64,
        edits=256,
        threads=4,
        loops=7,
        block=128,
        repeats=5,
        warmup=1,
        mib=512,
    ).items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--no-serial", action="store_true")
    p.add_argument("--saturate", action="store_true")
    a = p.parse_args()
    if (
        min(a.context - 1, a.width, a.edits, a.loops, a.block, a.repeats, a.threads, a.mib) < 1
        or a.warmup < 0
    ):
        p.error("invalid sizes")
    benchmark(a)
