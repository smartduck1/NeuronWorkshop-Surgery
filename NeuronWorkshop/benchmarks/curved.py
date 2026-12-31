"""Compare exhaustive normalized scores with a search over sign changes.

The local file is optional. Provide the eight arrays base, anchor, step,
q, scale, valid, truth and group, or run the synthetic control. All methods
start from the same reduced curve. Include coefficient preparation in an
additional trial with --raw. No text or neural outputs are generated.
"""

from pathlib import Path
import json, math, sys, platform, argparse, statistics, time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.curves import Line
from neuronkit.curve_cpu import histogram
from neuronkit.norm_path import NormPath
from safetensors.torch import load_file


def synthetic(n, classes, width, hidden, seed):
    g = torch.Generator().manual_seed(seed)

    def v(*s):
        return torch.randn(*s, generator=g, dtype=torch.float32)

    activation = v(n, hidden)
    x = torch.nn.functional.normalize(v(n, width))
    z = torch.nn.functional.normalize(v(n, width))
    p = activation.square().sum(1) + 32.0
    send = 0.03 * v(width, hidden)
    read = v(width, classes)
    rate = 0.1 + torch.rand(width, generator=g) * 0.4
    proposed = activation + 3 * v(n, hidden)
    label = v(n, classes).argmax(1)
    rows = dict(
        x=x, z=z, power=p, old=activation, rate=rate, read=read, send=send, proposed=proposed
    )
    w = pack(rows)
    label[::2] = w.relative(0.0)[::2].argmax(1)
    label[1::2] = w.relative(1.0)[1::2].argmax(1)
    mask = torch.nn.functional.one_hot(label, classes).bool()
    if classes >= 3:
        mask[::8, 0] = True
    return dict(**rows, truth=label, valid=mask, group=torch.arange(n) // 4)


def pack(t):
    return NormPath(*(t[k] for k in ("x", "z", "power", "old", "rate", "read", "send"))).line(
        t["proposed"]
    )


def dense(line, valid, groups, steps, margin, block):
    a, l, d, w, s = line.base, line.anchor, line.step, line.q, line.scale
    i, j, k = w.unbind(1)
    levels = torch.arange(steps + 1, dtype=torch.double) / steps
    ids, mapping = groups.unique(sorted=True, return_inverse=True)
    truth = valid.gather(1, line.relative(0.0).argmax(1, keepdim=True)).flatten()
    protected = torch.ones(len(ids), dtype=torch.bool)
    protected.scatter_reduce_(0, mapping, truth, "amin")
    results = []
    for t in levels.split(block):
        y = t[:, None]
        root = (i + y * (2 * j + y * k)).sqrt()
        score = l + d * y[:, :, None] + a * root[:, :, None]
        if margin == 0.0:
            hit = valid.gather(1, score.argmax(2).T).T
        else:
            target = score.masked_fill(~valid, -torch.inf).amax(2)
            rival = score.masked_fill(valid, -torch.inf).amax(2)
            hit = target - rival >= margin * s
        full = torch.ones(len(t), len(ids), dtype=torch.bool)
        full.scatter_reduce_(1, mapping[None, :].expand(len(t), -1), hit, "amin")
        results.append(torch.stack([full.sum(1), (protected & ~full).sum(1)]))
    return torch.cat(results, 1)


def exact(line, valid, groups, steps, margin):
    r = line.scan(valid, group=groups, steps=steps, margin=margin)
    v = torch.empty(2, steps + 1, dtype=torch.long)
    for a, b, k, z in r.segments():
        v[0, a : b + 1] = k
        v[1, a : b + 1] = z
    return v


def compiled(line, valid, groups, steps, margin):
    return torch.stack(histogram(line, valid, group=groups, steps=steps, margin=margin))


def challenger(threads):
    import numba
    import numpy as np

    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))

    @numba.njit(parallel=True, fastmath=False, cache=False)
    def scores(A, L, D, Q, S, T, G, H, steps, margin):
        n, c = A.shape
        stats = np.zeros((2, steps + 1), np.int64)
        for m in numba.prange(steps + 1):
            y = m / steps
            ok = 0
            lost = 0
            valid = True
            for j in range(n):
                if valid:
                    root = math.sqrt(Q[j, 0] + y * (2 * Q[j, 1] + y * Q[j, 2]))
                    left = -np.inf
                    right = -np.inf
                    peak = -np.inf
                    top = -1
                    for i in range(c):
                        value = L[j, i] + D[j, i] * y + A[j, i] * root
                        if value > peak:
                            top = i
                            peak = value
                        if T[j, i]:
                            if value > left:
                                left = value
                        else:
                            if value > right:
                                right = value
                    valid = T[j, top] if margin == 0.0 else left - right >= margin * S[j]
                if j == n - 1 or G[j + 1] != G[j]:
                    if valid:
                        ok += 1
                    elif H[j]:
                        lost += 1
                    valid = True
            stats[0, m] = ok
            stats[1, m] = lost
        return stats

    def call(line, truth, group, steps, margin):
        if (group[1:] < group[:-1]).any():
            raise ValueError("dense challenger expects ordered group IDs")
        labels, ids = group.unique_consecutive(return_inverse=True)
        base = truth.gather(1, line.relative(0.0).argmax(1, keepdim=True)).flatten()
        before = torch.ones(len(labels), dtype=torch.bool)
        before.scatter_reduce_(0, ids, base, "amin")
        return torch.from_numpy(
            scores(
                *(
                    x.contiguous().numpy()
                    for x in (
                        line.base,
                        line.anchor,
                        line.step,
                        line.q,
                        line.scale,
                        truth,
                        group,
                        before[ids],
                    )
                ),
                steps,
                margin,
            )
        )

    return call


def run(args):
    data = (
        load_file(args.input)
        if args.input
        else synthetic(args.count, args.classes, args.width, args.hidden, args.seed)
    )
    raw = load_file(args.raw) if args.raw else data if not args.input else None
    valid, groups = data["valid"], data["group"]
    t0 = time.perf_counter_ns()
    if raw:
        line = pack(raw)
        for k in ("valid", "truth", "group"):
            if not torch.equal(raw[k], data[k]):
                raise ValueError("different panels")
    else:
        line = Line(*(data[k] for k in ("base", "anchor", "step", "q", "scale")))
    setup = (time.perf_counter_ns() - t0) * 1e-6
    if args.input and args.raw:
        for k, t in vars(line).items():
            torch.testing.assert_close(data[k], t, atol=1e-10, rtol=1e-10)
    spec = (valid, groups, args.steps, args.margin)
    methods = dict(reference=lambda: exact(line, *spec))
    if not args.no_dense:
        methods["torch"] = lambda: dense(line, *spec, args.block)
    import_ms = None
    if not args.no_numba:
        before = time.perf_counter_ns()
        import numba  # noqa: F401  Measure optional compiler import cost.

        import_ms = (time.perf_counter_ns() - before) * 1e-6
        methods["compiled"] = lambda: compiled(line, *spec)
        if not args.no_dense:
            challenge = challenger(args.threads)
            methods["numba_dense"] = lambda: challenge(line, *spec)
    if raw is not None:
        fast = exact if args.no_numba else compiled
        methods["including_setup"] = lambda: fast(pack(raw), *spec)
    reference = exact(line, *spec)
    order = list(methods)
    timings = []
    for i in range(args.repeats + args.warmup):
        row = {}
        for name in order:
            t = time.perf_counter_ns()
            actual = methods[name]()
            row[name] = (time.perf_counter_ns() - t) * 1.0e-6
            if not torch.equal(actual, reference):
                raise ValueError("mismatch " + name + " " + str((actual != reference).sum().item()))
        print(i, row, flush=True)
        order = order[1:] + order[:1]
        timings.append(row)
    measured = timings[args.warmup :]
    typical = {k: statistics.median(v[k] for v in measured) for k in methods}
    winner = "reference" if args.no_numba else "compiled"
    summary = line.scan(valid, group=groups, steps=args.steps, margin=args.margin)
    return dict(
        source="local" if args.input else "synthetic",
        rows=len(valid),
        outputs=valid.size(1),
        grid=args.steps + 1,
        margin=args.margin,
        groups=len(summary.groups),
        seed=args.seed,
        stats=summary.stats,
        equal=True,
        peak=int(reference[0].max()),
        best_guarded=summary.best().get("successes"),
        torch=str(torch.__version__),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        optional_import_ms=import_ms,
        initial_setup_ms=setup,
        first_ms=timings[0],
        warmup=args.warmup,
        times_ms=measured,
        median_ms=typical,
        fast=winner,
        ratios={m: typical[m] / typical[winner] for m in methods if m != winner},
        conservative={
            m: min(t[m] for t in measured) / max(t[winner] for t in measured)
            for m in methods
            if m != winner
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--raw", type=Path)
    for k, v in dict(
        count=2048,
        classes=12,
        width=256,
        hidden=8,
        seed=795912,
        steps=1024,
        block=12,
        threads=4,
        repeats=4,
        warmup=1,
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--margin", type=float, default=0.01)
    p.add_argument("--no-numba", action="store_true")
    p.add_argument("--no-dense", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists()
        or min(
            args.count, args.width, args.hidden, args.steps, args.threads, args.repeats, args.block
        )
        <= 0
        or args.classes < 2
        or args.warmup < 0
        or args.margin < 0
        or (args.raw and not args.input)
    ):
        raise ValueError("invalid benchmark settings or existing file")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    result = run(args)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("ratios", result["ratios"])


if __name__ == "__main__":
    main()
