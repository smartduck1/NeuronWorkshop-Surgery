"""Benchmark sparse visual recurrence against the same learned operator.

Report trace storage, warm reuse, full schedule construction and a
different baseline that already knows event sparsity. No language model
inference or disk read in the timer. Synthetic controls by default.
"""

from __future__ import annotations
from pathlib import Path
import argparse, json, statistics, time, sys, platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from neuronkit.waypoints import Schedule
from neuronkit.contraction import Bounded

LIMIT = 2 * 1024**3


def measures(fn, repeats):
    runs = []
    for _ in range(repeats):
        tic = time.perf_counter_ns()
        v = fn()
        runs.append((time.perf_counter_ns() - tic) * 1.0e-9)
        del v
    return dict(seconds=runs, median=statistics.median(runs), minimum=min(runs), maximum=max(runs))


def cell(p, q, actions, source, g):
    if source:
        from safetensors.torch import load_file

        data = load_file(source)
        return Bounded(data["left"], data["right"])

    def rotation(size):
        return torch.linalg.qr(torch.randn(actions, size, size, generator=g)).Q

    return Bounded(rotation(p), rotation(q))


@torch.no_grad()
def compare(op, n, t, steps, repeats, g, check=True):
    p, q = op.left.size(1), op.right.size(1)
    k = len(op.left)
    assert 1 <= steps <= t
    element = op.left.element_size()
    estimated = element * n * p * q * t
    if estimated > 1024**3:
        raise ValueError("reduce input size")
    x = torch.zeros(n, t, p, q)
    enter = torch.zeros(n, t, 1)
    rates = torch.zeros(n, t, k)
    for j in range(n):
        changes = torch.randperm(t, generator=g)[:steps]
        changes = changes.sort().values
        x[j, changes[0]] = torch.randn(p, q, generator=g)
        enter[j, changes[0]] = 1.0
        rates[j, changes[1:]] = torch.rand(steps - 1, k, generator=g)

    def plan():
        return Schedule(enter, rates)

    prepared = plan()
    packed = x[prepared.locations]

    def dense():
        return op(x, enter, rates, max_bytes=LIMIT)

    def compact():
        return prepared.run(op, packed, max_bytes=LIMIT)

    def full():
        a = plan()
        return a.run(op, x[a.locations], max_bytes=LIMIT)

    def known():
        # Already sparse vectorized across rows. Determine active frames
        # from detector traces, no knowledge of their locations supplied.
        live = (rates.amax(2) > 0) | (enter[:, :, 0] > 0)
        count = int(live.sum(1).max())
        row, ix = live.nonzero(as_tuple=True)
        depth = torch.arange(len(ix)) - (live.sum(1).cumsum(0) - live.sum(1))[row]
        art = x.new_zeros(n, count, p, q)
        inp = enter.new_zeros(n, count, 1)
        step = rates.new_zeros(n, count, k)
        art[row, depth] = x[row, ix]
        inp[row, depth] = enter[row, ix]
        step[row, depth] = rates[row, ix]
        return op(art, inp, step, max_bytes=LIMIT)

    v = dense()
    a = compact()
    b = full()
    u = known()
    assert v.numel() * element == a.dense_bytes and torch.equal(a.values, b.values)
    err = 0.0
    for i in range(0, t, 256):
        rows = torch.arange(n)[:, None].expand(n, min(256, t - i))
        times = torch.arange(i, min(i + 256, t))[None, :].expand_as(rows)
        z = a.gather(rows, times)
        diff = float((z - v[rows, times]).abs().max())
        err = max(err, diff)
        if check:
            torch.testing.assert_close(z, v[rows, times], atol=2.0e-5, rtol=1.0e-5)
    if check:
        torch.testing.assert_close(u[:, -1], a.last(), atol=2.0e-5, rtol=1.0e-5)
    stored = a.bytes
    del v, u, a, b
    methods = {"dense": dense, "sparse_reuse": compact, "sparse_once": full, "event_batch": known}
    times = {k: [] for k in methods}
    for _ in range(repeats):
        for j in torch.randperm(4, generator=g):
            name = list(methods)[int(j)]
            times[name].extend(measures(methods[name], 1)["seconds"])
    stat = {
        k: dict(median=statistics.median(v), minimum=min(v), maximum=max(v), seconds=v)
        for k, v in times.items()
    }
    speed = {k: stat["dense"]["median"] / v["median"] for k, v in stat.items() if k != "dense"}
    return dict(
        batch=n,
        length=t,
        events_per_row=steps,
        sizes=[p, q],
        warmup=1,
        rounds=repeats,
        error=err,
        dense_bytes=estimated,
        compact_bytes=stored,
        storage_ratio=estimated / stored,
        clocks=stat,
        relative=speed,
    )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--input", help="Optional locally owned safe tensor bank with left and right")
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--threads", type=int, default=1)
    arg.add_argument("--rows", type=int, default=49)
    arg.add_argument("--features", type=int, default=48)
    arg.add_argument("--actions", type=int, default=2)
    arg.add_argument("--repeat", type=int, default=5)
    arg.add_argument("--seed", type=int, default=225902)
    arg.add_argument("workloads", nargs="*", help="Batch/length/changed-steps per row")
    a = arg.parse_args()
    if not (
        1 <= a.repeat <= 1000
        and 1 <= a.threads <= 128
        and 2 <= a.rows <= 512
        and 2 <= a.features <= 512
        and 1 <= a.actions <= 32
    ):
        arg.error("invalid trial")
    if a.output.exists():
        arg.error("output already exists")
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    op = cell(a.rows, a.features, a.actions, a.input, g)
    k, p, q = len(op.left), op.left.size(1), op.right.size(1)
    factored = (op.left.numel() + op.right.numel()) * op.left.element_size()
    dense = op.left.element_size() * k * p * p * q * q
    diff = None
    if dense * 3 <= 600 * 1024**2:
        x = torch.randn(11, p, q, generator=g)
        eq = op.dense(max_bytes=600 * 1024**2)
        diff = 0.0
        for j in range(k):
            z = torch.nn.functional.linear(x.flatten(1), eq[j]).view_as(x)
            y = op.left[j] @ x @ op.right[j]
            torch.testing.assert_close(z, y, atol=1.0e-5, rtol=1.0e-5)
            diff = max(diff, float((z - y).abs().max()))
        del eq
    results = dict(
        shape=[k, p, q],
        factor_bytes=factored,
        dense_operator_bytes=dense,
        operator_ratio=dense / factored,
        operator_error=diff,
        seed=a.seed,
        threads=a.threads,
        python=platform.python_version(),
        platform=platform.system(),
        torch=str(torch.__version__),
        source="external" if a.input else "orthogonal",
        studies=[],
    )
    trials = a.workloads or ["1/16/4", "1/128/128", "16/128/4", "1/1024/4", "1/16384/4"]
    for spec in trials:
        n, t, w = map(int, spec.split("/"))
        if not (n > 0 and t > 0 and 1 <= w <= t):
            arg.error("invalid workload")
        trial = compare(op, n, t, w, a.repeat, g)
        print(
            spec,
            "error",
            trial["error"],
            "bytes",
            round(trial["storage_ratio"], 2),
            "ratios",
            {k: round(v, 1) for k, v in trial["relative"].items()},
            flush=True,
        )
        results["studies"].append(trial)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
