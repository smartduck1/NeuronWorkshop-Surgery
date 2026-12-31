"""Independent precision checks for the protected comparison metric.

Solve a small full precision matrix when it fits, an explicit Woodbury
reduction, and the matrix-free contrast system on exactly the same inputs.
Includes basis preparation. Compare both the constraint Gram and actual
weight movement. The direct reference grows quadratically in parameters.
"""

import argparse
from pathlib import Path
import platform, time, sys, statistics, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from neuronkit.contrast_metric import ContrastPenalty, competitors


def sample(a):
    gen = torch.Generator().manual_seed(a.seed)
    n = a.guards + a.edits

    def draw(*shape):
        return torch.randn(*shape, dtype=torch.double, generator=gen)

    if a.input:
        from safetensors.torch import load_file

        t = load_file(a.input)
        x = t["states"]
        s = t["scores"]
        if x.size(1) < a.width or len(x) != len(s) or len(x) < n:
            raise ValueError("check local input size")
        indices = torch.randperm(x.size(1), generator=gen)[: a.width]
        gains = torch.ones(s.size(1), dtype=s.dtype)
        gains[-1] = 0.0
        i, q, _ = competitors(s, gains, maximum=n)
        order = torch.randperm(n, generator=gen)
        q = q[order]
        x = x[i[order]][:, indices].double()
    else:
        x = draw(n, a.width)
        q = draw(n, a.classes)
    x = torch.nn.functional.normalize(x)
    q = torch.nn.functional.normalize(q)
    k = a.guards
    return x[:k], q[:k], x[k:], q[k:], draw(a.edits)


def materialize(x, q):
    return (q[:, :, None] * x[:, None, :]).flatten(1)


def dense(x, q, u, a, v):
    B = materialize(x, q)
    A = materialize(u, a)
    M = B.T @ B
    M.diagonal().add_(1.0)
    L = torch.linalg.cholesky(M)
    delta = torch.cholesky_solve(A.T, L)
    return A @ delta, delta @ v


def explicit(x, q, u, a, v):
    B = materialize(x, q)
    A = materialize(u, a)
    G = B @ B.T
    G.diagonal().add_(1.0)
    Y = torch.cholesky_solve(B @ A.T, torch.linalg.cholesky(G))
    delta = A.T - B.T @ Y
    return A @ delta, delta @ v


def factored(x, q, u, a, v):
    op = ContrastPenalty(x, q).kernel(u, a)
    return op.gram, op.recovery(v).flatten()


def bench(args):
    values = sample(args)
    p = values[0].size(1) * values[1].size(1)
    if 64 * p * (args.guards + args.edits) > 2 * 1024**3:
        raise ValueError("explicit reference would exceed 2 GiB")
    methods = dict(explicit=explicit, factored=factored)
    if args.dense:
        if p > 6144:
            raise ValueError("direct reference limited to 6144 weight coordinates")
        methods["dense"] = dense
    runs = []
    worst = 0.0
    for i in range(args.warmup + args.repeats):
        results = {}
        times = {}
        order = list(methods)
        offset = i % len(methods)
        for name in order[offset:] + order[:offset]:
            t = time.perf_counter_ns()
            results[name] = methods[name](*values)
            times[name] = (time.perf_counter_ns() - t) * 1.0e-6
        for name in methods:
            for a, b in zip(results[name], results["factored"], strict=True):
                torch.testing.assert_close(a, b, rtol=1.0e-9, atol=1.0e-10)
                worst = max(worst, float((a - b).abs().max()))
        print(i, times, flush=True)
        runs.append(times)
    measured = runs[args.warmup :]
    typical = {k: statistics.median(r[k] for r in measured) for k in methods}
    return dict(
        source="local" if args.input else "synthetic",
        seed=args.seed,
        torch=str(torch.__version__),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        width=args.width,
        outputs=values[1].size(1),
        parameters=p,
        guards=args.guards,
        edits=args.edits,
        reference_matrix_bytes=8 * p * p,
        warmup=args.warmup,
        max_absolute_error=worst,
        first_ms=runs[0],
        times_ms=measured,
        median_ms=typical,
        ratio={k: typical[k] / typical["factored"] for k in methods if k != "factored"},
        conservative={
            k: min(r[k] for r in measured) / max(r["factored"] for r in measured)
            for k in methods
            if k != "factored"
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--dense", action="store_true")
    for k, v in dict(
        width=256, classes=8, guards=128, edits=16, threads=4, repeats=5, warmup=1, seed=2741
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args()
    if (
        min(a.width, a.classes, a.guards, a.edits, a.threads, a.repeats) < 1
        or a.warmup < 0
        or a.output.exists()
    ):
        raise ValueError("invalid settings or result already exists")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    result = bench(a)
    with a.output.open("x", encoding="utf-8") as h:
        json.dump(result, h, indent=2, allow_nan=False)
    print("ratios", result["ratio"], "max error", result["max_absolute_error"])


if __name__ == "__main__":
    main()
