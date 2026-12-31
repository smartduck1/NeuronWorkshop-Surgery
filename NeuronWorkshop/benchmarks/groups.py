"""Compare repeated same-group logit shifts with full attention recomputation.
Single frozen attention row, float64, CPU. The batched reference uses a
matrix product with shared V. Include the grouping cost and all checks.
"""

import argparse, json, statistics, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.group_keys import GroupSweep


def inputs(a):
    gen = torch.Generator().manual_seed(a.seed)
    if a.input:
        from safetensors.torch import load_file

        q = load_file(a.input)
        z, v, h = q["logits"].reshape(1, -1).double(), q["values"].double(), q["groups"]
        g = int(h.max()) + 1
        if v.ndim != 2 or h.ndim != 1 or h.shape[0] != z.numel() or len(v) != len(h):
            raise ValueError("expected one attention row, aligned values and group IDs")
    else:
        g = a.groups
        z = 1.8 * torch.randn((1, a.context), dtype=torch.double, generator=gen)
        v = torch.randn((a.context, a.width), dtype=torch.double, generator=gen)
        # Adjacent tokens are likely to be in the same group.
        h = torch.arange(a.context) * g // a.context
    offset = torch.randn((a.edits, g), dtype=torch.double, generator=gen) * 5.0
    visible = h[z[0].isfinite()].unique()
    if len(visible) < 2:
        raise ValueError("need two visible groups or more")
    if a.saturate:
        z[0, z.argmax()] += 100.0
    offset[::7, h[z.argmax()]] = -torch.inf
    offset[0] = 0.0
    return z, v, h, g, offset


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    z, v, h, g, offset = inputs(a)
    n = a.edits
    rows = torch.zeros(n, dtype=torch.long)
    k, d = v.shape
    block = min(n, a.block)
    size = 8 * (k * d + k * (5 + 4 * block) + n * (d * 6 + g * 6))
    if size > a.mib * 1024**2:
        raise ValueError("requested working size exceeds memory limit")

    def serial():
        return torch.stack([(z[0] + delta.index_select(0, h)).softmax(0) @ v for delta in offset])

    def batch():
        return torch.cat(
            [(z + delta.index_select(1, h)).softmax(1) @ v for delta in offset.split(block)]
        )

    def compressed():
        return plan.evaluate(rows, offset).values

    work = {"batch": batch, "compressed": compressed}
    if not a.no_serial:
        work["serial"] = serial
    times = {key: [] for key in [*work, "build", "first"]}
    detail = []
    for i in range(a.repeats + a.warmup):
        start = time.perf_counter()
        plan = GroupSweep(z, v, h, g, max_bytes=a.mib * 1024**2)
        elapsed = time.perf_counter() - start
        y = {}
        sec = dict(build=elapsed)
        methods = list(work)
        j = i % len(work)
        for key in methods[j:] + methods[:j]:
            calls = a.loops if key == "compressed" else 1
            start = time.perf_counter()
            for _ in range(calls):
                y[key] = work[key]()
            sec[key] = (time.perf_counter() - start) / calls
        sec["first"] = sec["build"] + sec["compressed"]
        error = {}
        for key, pred in y.items():
            if key == "batch":
                continue
            torch.testing.assert_close(pred, y["batch"], atol=1.0e-11, rtol=1.0e-10)
            delta = (pred - y["batch"]).abs()
            error[key] = dict(
                peak=float(delta.max()),
                rms=float(delta.square().mean().sqrt()),
                top_drift=int((pred.argmax(1) != y["batch"].argmax(1)).sum()),
            )
        if i >= a.warmup:
            for method, m in sec.items():
                times[method].append(m)
            detail.append(error)
        print(i, sec, error["compressed"])
    med = {key: statistics.median(values) for key, values in times.items()}
    ratios = {
        ref: {
            m: dict(median=med[ref] / med[m], conservative=min(times[ref]) / max(times[m]))
            for m in ("compressed", "first")
        }
        for ref in work
        if ref != "compressed"
    }
    report = dict(
        challenge="same attention query, common offset within each group",
        real=bool(a.input),
        shape=[k, d],
        groups=g,
        edits=n,
        block=block,
        dominant=a.saturate,
        storage_bytes=plan.stored_bytes,
        threads=a.threads,
        seed=a.seed,
        repeats=a.repeats,
        warmup=a.warmup,
        loops=a.loops,
        torch=str(torch.__version__),
        times=times,
        medians=med,
        ratios=ratios,
        errors=detail,
    )
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    print(ratios)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    for name, init in dict(
        context=1024,
        width=64,
        groups=6,
        edits=512,
        threads=4,
        block=128,
        seed=258204,
        warmup=1,
        repeats=5,
        loops=7,
        mib=512,
    ).items():
        p.add_argument("--" + name, type=int, default=init)
    p.add_argument("--saturate", action="store_true")
    p.add_argument("--no-serial", action="store_true")
    a = p.parse_args()
    if (
        min(a.context, a.width, a.groups, a.edits, a.block, a.threads, a.repeats, a.loops, a.mib)
        < 1
        or a.warmup < 0
    ):
        p.error("use positive dimensions and nonnegative warmup")
    main(a)
