"""Time the public API in one version, with the same threads, data, and work per call.

Run compare.py from a different directory to benchmark two extracted installations.
A private tensor source can replace the included deterministic synthetic workload.
"""

import argparse
import os
import sys
from pathlib import Path
import hashlib
import time
import platform
import json
import statistics
import gc


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument(
        "--profile",
        choices=[
            "tiny",
            "smoke",
            "normal",
            "wide",
            "coverage",
            "slow",
            "narrow",
            "primal",
            "large",
        ],
        default="smoke",
    )
    p.add_argument("--only", nargs="+")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=233313)
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.threads < 1:
        p.error("invalid run settings")
    return args


def configure(args):
    sys.path.insert(0, str(args.root.resolve()))
    for name in ("MKL", "OPENBLAS", "OMP", "NUMEXPR"):
        os.environ[name + "_NUM_THREADS"] = str(args.threads)
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    return np, torch


def make_data(torch, args, d, n):
    from torch.nn.functional import normalize

    rng = torch.Generator().manual_seed(args.seed + d + n)

    def draw(*dims):
        return torch.randn(*dims, generator=rng)

    K = 4
    if args.input:
        from safetensors.torch import load_file

        z = load_file(args.input)
        suffix = {2560: "3_in", 7168: "3_out", 7200: "34_out"}[d]
        X = z["board_" + suffix].float()
        Y = z["labels"]
        P = z["unrelated_" + suffix].float()
        N = min(int((Y == k).sum()) for k in range(K))
        ids = torch.stack([(Y == k).nonzero().flatten()[:N] for k in range(K)], 1).flatten()
        if n > min(len(P), len(ids) - 8):
            raise ValueError("too few real samples")
        x = X[ids[:n]]
        y = Y[ids[:n]]
        p = P[:n]
        views = X[ids[n : n + 8]]
    else:
        y = torch.arange(n) % K
        c = normalize(draw(K, d))
        x = normalize(0.55 * c[y] + normalize(draw(n, d)))
        p = normalize(draw(n, d))
        views = normalize(0.55 * c[torch.arange(8) % K] + normalize(draw(8, d)))
    w = draw(K, d)
    trigger = (x.mean(0) * 10).view(d, 1).contiguous()
    return x.contiguous(), p.contiguous(), y.contiguous(), w, views.contiguous(), trigger


def operations(args, torch):
    from neuronkit.anchor import anchor_direction
    from neuronkit.margin import disjoint_directions
    from neuronkit.paths import gate_library
    from neuronkit.class_gate import class_gates
    from neuronkit.gate_repair import refit_gate, quiet_projection
    from neuronkit.forecast import forecast_rows
    import neuronkit

    if Path(neuronkit.__file__).resolve().parent.parent != args.root.resolve():
        raise ValueError("version mismatch")

    def bench_data(data):
        x, p, y, w, views, trigger = data
        labels = torch.nn.functional.one_hot(y, 4).bool()
        before = labels[:, :3].float()
        motion = (2 * y.remainder(2) - 1).float().view(-1, 1)
        after = labels.roll(1, 1)[:, :3].float()
        x_np, p_np, y_np, w_np = [v.numpy() for v in (x, p, y, w)]
        return {
            "anchor": lambda: anchor_direction(views[0], p)[0],
            "constrained": lambda: disjoint_directions(views[:4], p, pins=views[4:])[0],
            "library": lambda: torch.from_numpy(gate_library(x_np, y_np, p_np, w_np)[0]),
            "forecast": lambda: forecast_rows(x, before, motion, after, trigger),
            "classify": lambda: class_gates(x, labels, avoid=[(p, 0.9, 25.0)], steps=48)[0],
            "refit": lambda: refit_gate(w, x, p, iterations=48)[0],
            "quiet": lambda: quiet_projection(w, x, p, margin=1.0, tolerance=0.05, max_steps=128)[
                0
            ],
        }

    return bench_data


def summarize(torch, name, o, data):
    x, p, y, w, views, trigger = data
    if name == "forecast":
        g, u, v, q = o
        a = torch.cat([x, views, p])
        shown = torch.nn.functional.silu(a @ g) * (a @ u) @ v
        return {"z": shown, "q": q, "observed": shown[: len(x)].argmax(1)}
    if name == "library":
        a = torch.cat([x, p, views]).double() @ o.transpose(1, 2)
        return {"z": o, "drive": a, "observed": a.argmax(-1)}
    if name in ("anchor", "constrained"):
        drive = torch.cat([views, p]) @ o
        pins = (
            (drive[:1] - 1).abs().max()
            if name == "anchor"
            else (drive[:8] - torch.eye(8, 4)).abs().max()
        )
        return {"z": o, "drive": drive, "residual": pins.reshape(1)}
    drive = torch.cat([x, p, views]) @ o.T
    return {"z": o, "drive": drive, "observed": (drive > 0).long()}


def main():
    args = get_args()
    np, torch = configure(args)
    from safetensors.torch import save_file

    args.out.mkdir(parents=True, exist_ok=False)
    ops = operations(args, torch)
    shapes = {
        "tiny": [(64, 8)],
        "smoke": [(2560, 16)],
        "normal": [(2560, k) for k in (8, 32, 128, 256)],
        "wide": [(7168, k) for k in (8, 32, 128, 256)],
        "coverage": [(2560, 128), (7168, 32)],
        "slow": [(7168, 32)],
        "narrow": [(2560, 32)],
        "primal": [(64, 256), (256, 512), (1024, 1536)],
        "large": [(4096, 64), (8192, 32)],
    }[args.profile]
    run = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        seed=args.seed,
        warmup=args.warmup,
        real=args.input is not None,
        profile=args.profile,
        repeat=args.repeats,
    )
    (args.out / "config.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    failed = 0
    with torch.inference_mode(), (args.out / "times.jsonl").open("x", encoding="utf-8") as log:
        for d, n in shapes:
            data = make_data(torch, args, d, n)
            key = hashlib.sha256(b"".join(a.numpy().tobytes() for a in data)).hexdigest()
            fs = ops(data)
            for name in args.only or fs.keys():
                row = dict(method=name, d=d, n=n, input=key)
                gc.collect()
                try:
                    f = fs[name]
                    for _ in range(args.warmup):
                        f()
                    elapsed = []
                    for _ in range(args.repeats):
                        t = time.perf_counter_ns()
                        value = f()
                        elapsed.append(time.perf_counter_ns() - t)
                    raw = summarize(torch, name, value, data)
                    if not all(torch.isfinite(v).all() for v in raw.values()):
                        raise ValueError("nonfinite result")
                    save_file(
                        {k: v.contiguous().clone() for k, v in raw.items()},
                        args.out / f"{name}_{d}_{n}.safetensors",
                    )
                    row.update(ns=elapsed, median=statistics.median(elapsed))
                    print(d, n, name, round(row["median"] / 1e6, 4), "ms", flush=True)
                    del value, raw
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    row["error"] = str(exc)[:160]
                    failed += 1
                    print(d, n, name, row["error"], flush=True)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
