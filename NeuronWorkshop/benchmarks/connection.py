"""Single-connection response experiment. Dense vs cached vs serial independent local interventions.

Times only the frozen MLP and scalar probe at the same precision. Dense reference
caches the unedited up branch. The serial incremental run reuses the same cache
as batched scoring. Neither represents timing of whole-network generation.
"""

from __future__ import annotations
import argparse, statistics, time, json, sys, os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--input", type=Path, help="Optional local panel. Keys x, gate, up, down, probe, sg, su."
    )
    p.add_argument("--threads", default=4, type=int)
    p.add_argument("--count", default=128, type=int)
    p.add_argument("--width", default=96, type=int)
    p.add_argument("--hidden", default=192, type=int)
    p.add_argument("--rows", default=32, type=int)
    p.add_argument("--repeats", default=5, type=int)
    p.add_argument("--warmup", default=1, type=int)
    p.add_argument("--seed", default=52351, type=int)
    p.add_argument("--precision", choices=["float", "double"], default="double")
    a = p.parse_args()
    if min(a.count, a.threads, a.rows, a.repeats, a.width, a.hidden) < 1 or a.warmup < 0:
        p.error("invalid run")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for k in ("OMP", "OPENBLAS", "MKL"):
        os.environ[k + "_NUM_THREADS"] = str(a.threads)
    import torch
    from torch.nn import functional as F
    from neuronkit.cellscan import CellScan

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    dt = torch.double if a.precision == "double" else torch.float
    rng = torch.Generator().manual_seed(a.seed)
    if a.input:
        from safetensors.torch import load_file

        z = load_file(a.input)
        x, g, u, w, p, sg, su = [z[k] for k in ("x", "gate", "up", "down", "probe", "sg", "su")]
        if len(x) < a.rows or len(x) != len(p):
            raise ValueError("incomplete inputs")
        x, p = x[: a.rows], p[: a.rows]
    else:

        def draw(*shape):
            return torch.randn(*shape, generator=rng)

        d, h = a.width, a.hidden
        x, p = [F.normalize(draw(a.rows, d)) for _ in range(2)]
        g, u = [draw(h, d) for _ in range(2)]
        w = draw(d, h)
        sg, su = [0.5 + torch.rand(h, generator=rng) for _ in range(2)]
    eps = 1.0e-6

    def warm():
        return CellScan(
            x, g, u, w, p, eps=eps, scale_gate=sg, scale_up=su, precision=dt, max_bytes=2 * 1024**3
        )

    orig = g.to(dt).clone()
    y = x.to(dt)
    r = p.to(dt)
    out = w.to(dt)
    gate_scale = sg.to(dt)
    up = (y @ u.to(dt).T) * su.to(dt)

    def full():
        hidden = F.silu((y @ orig.T) * gate_scale) * up
        hidden = hidden * torch.rsqrt(hidden.square().sum(1, keepdim=True) + eps)
        return ((hidden @ out.T) * r).sum(1)

    old = full()
    # Include active input channels and influential output rows as well as random cells.
    width = g.size(1)
    active_x = y.abs().mean(0).topk(min(width, 64)).indices
    active_g = (up.abs() * (r @ out).abs()).mean(0).topk(min(len(g), 64)).indices

    def choose(n, ids):
        return torch.cat(
            [
                torch.randint(n, (a.count // 2,), generator=rng),
                ids[torch.randint(len(ids), (a.count - a.count // 2,), generator=rng)],
            ]
        )

    ii = choose(len(g), active_g)
    jj = choose(width, active_x)
    v0 = g[ii, jj].to(dt)
    step = g.to(dt).std() * torch.tensor([0.2, 1.0, 4.0, 16.0], dtype=dt)[torch.arange(a.count) % 4]
    sign = 2 * torch.randint(2, (a.count,), generator=rng) - 1
    values = (v0 + sign * step).to(g.dtype)
    cases = list(zip(ii.tolist(), jj.tolist()))

    def dense():
        answers = []
        for k, (i, j) in enumerate(cases):
            orig[i, j] = values[k]
            answers.append(full())
            orig[i, j] = v0[k]
        return torch.stack(answers)

    def packed():
        return cache.score("gate", ii, jj, values).drive

    def serial():
        return torch.cat([v.drive for _, v in cache.batches("gate", ii, jj, values, size=1)])

    times = {k: [] for k in ("dense", "serial", "setup", "packed")}
    results = []

    def measure(name, fn):
        t = time.perf_counter()
        value = fn()
        times[name].append(time.perf_counter() - t)
        return value

    def repeated():
        v = None
        for _ in range(64):
            v = packed()
        return v

    for i in range(a.warmup + a.repeats):
        cache = measure("setup", warm)
        functions = {"serial": serial, "packed": repeated, "dense": dense}
        samples = {}
        order = tuple(functions)
        order = order[i % 3 :] + order[: i % 3]
        for name in order:
            samples[name] = measure(name, functions[name])
        times["packed"][-1] /= 64
        ref, batched = samples["dense"], samples["packed"]
        torch.testing.assert_close(samples["serial"], batched, atol=1e-8, rtol=1.0e-5)
        delta = ref - old
        err = (batched - ref).abs()
        stats = dict(
            max_absolute=float(err.max()),
            mean_absolute=float(err.mean()),
            rms_effect=float(delta.square().mean().sqrt()),
            changed_sign=int(((ref > 0) != (old > 0)).sum()),
            disagreements=int(((ref > 0) != (batched > 0)).sum()),
            base=float((cache.base - old).abs().max()),
            effect_order_equal=bool(torch.equal(ref.argmax(0), batched.argmax(0))),
        )
        if not torch.isfinite(ref).all():
            raise ValueError("invalid reference scores")
        if i >= a.warmup:
            results.append(stats)
        print(i, stats, round(times["dense"][-1], 3), round(times["packed"][-1], 7))
    data = {k: v[a.warmup :] for k, v in times.items()}
    med = {k: statistics.median(v) for k, v in data.items()}
    cold = [a + b for a, b in zip(data["setup"], data["packed"])]
    info = dict(
        candidates=len(cases),
        rows=len(x),
        cells=len(set(cases)),
        width=width,
        hidden=len(g),
        dtype=a.precision,
        real=bool(a.input),
        seed=a.seed,
        threads=a.threads,
        errors=results,
        times=data,
        medians=med,
        factor=med["dense"] / med["packed"],
        minimum_factor=min(data["dense"]) / max(data["packed"]),
        serial_factor=med["serial"] / med["packed"],
        factor_including_setup=med["dense"] / statistics.median(cold),
        repeat_packed=64,
        torch=str(torch.__version__),
    )
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=1, allow_nan=False)
    print(
        "ratios",
        info["factor"],
        info["minimum_factor"],
        info["factor_including_setup"],
        info["serial_factor"],
    )


if __name__ == "__main__":
    main()
