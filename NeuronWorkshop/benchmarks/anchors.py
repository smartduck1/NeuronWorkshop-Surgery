"""Measure independent protected unit responses from a shared control panel.

The serial run calls the existing API once per request. The packed run fits
one fresh metric per panel, solves all requests and materializes diagnostics.
All timed variants return the directions, guard RMS, peak and target drives.
"""

from __future__ import annotations

import argparse
import json, hashlib, time, statistics, sys
from pathlib import Path
from solver_call import configure, make_data


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("serial", "packed"))
    p.add_argument("--input", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=233313)
    p.add_argument(
        "--shape", type=int, nargs=3, action="append", metavar=("WIDTH", "CONTROLS", "QUERIES")
    )
    a = p.parse_args()
    if min(a.repeats, a.threads) < 1 or a.warmup < 0:
        p.error("invalid settings")
    a.shape = a.shape or [[128, 16, 8], [512, 64, 32]]
    if any(min(d, n, k) < 1 for d, n, k in a.shape) or len(set(map(tuple, a.shape))) != len(
        a.shape
    ):
        p.error("invalid or duplicate shapes")
    return a


def peak():
    try:
        if sys.platform == "win32":
            import psutil

            return psutil.Process().memory_info().peak_wset
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
            1 if sys.platform == "darwin" else 1024
        )
    except (ImportError, AttributeError, OSError):
        return None


def main():
    a = args()
    np, torch = configure(a)
    from neuronkit import anchor
    from safetensors.torch import save_file

    if Path(anchor.__file__).resolve().parent.parent != a.root.resolve():
        raise ValueError("version mismatch")
    if a.mode == "packed":
        from neuronkit.protect import ProtectedMetric

    def serial(x, p):
        work = [anchor.anchor_direction(h, p) for h in x]
        w = torch.stack([u for u, r in work])
        return w, torch.tensor([[r["anchor_rms"], r["anchor_peak"], r["target"]] for u, r in work])

    def packed(x, p):
        return reuse(x, ProtectedMetric(p))

    def reuse(x, metric):
        v = metric.anchors(x)
        return v.directions, torch.stack([v.rms, v.peak, (v.directions * x).sum(1)], 1)

    def taken(fn, *xs):
        times = []
        for i in range(-a.warmup, a.repeats):
            now = time.perf_counter_ns()
            w, diag = fn(*xs)
            ns = time.perf_counter_ns() - now
            if i >= 0:
                times.append(ns)
            if not torch.isfinite(w).all() or not torch.isfinite(diag).all():
                raise ValueError("invalid directions")
        return times, w, diag

    a.out.mkdir()
    cfg = dict(
        repeat=a.repeats,
        warmup=a.warmup,
        threads=a.threads,
        shapes=a.shape,
        seed=a.seed,
        real=bool(a.input),
        torch=torch.__version__,
    )
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1))
    with (a.out / "times.jsonl").open("x") as output:
        for d, n, k in a.shape:
            x, p, *_ = make_data(torch, a, d, max(n, k))
            x = x[:k]
            p = p[:n]
            key = hashlib.sha256(x.numpy().tobytes() + p.numpy().tobytes()).hexdigest()
            times, w, diag = taken(serial if a.mode == "serial" else packed, x, p)
            info = dict(mode=a.mode, input=key, ns=times, peak_rss_bytes=peak())
            if a.mode == "packed":
                metric = ProtectedMetric(p)
                warm, v, b = taken(reuse, x, metric)
                torch.testing.assert_close(v, w)
                torch.testing.assert_close(b, diag)
                info.update(warm_ns=warm, factor_bytes=metric.describe()["factor_bytes"])
            else:
                info.update(factor_bytes=4 * d * d)
            save_file(dict(direction=w, diagnostics=diag), a.out / f"{d}_{n}_{k}.safetensors")
            print(
                d,
                n,
                k,
                "ms",
                round(statistics.median(times) * 1e-6, 3),
                "peak",
                info["peak_rss_bytes"],
                flush=True,
            )
            print(json.dumps(info), file=output, flush=True)


if __name__ == "__main__":
    main()
