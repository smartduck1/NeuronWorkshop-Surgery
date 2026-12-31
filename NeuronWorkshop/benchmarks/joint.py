"""Joint interventions at real MLP geometry, checked against every dense forward.

Every candidate edits two distinct gate cells feeding one channel, one value
cell in that channel and one cell carrying it to the output. Frozen inputs and
one scalar probe per case. Neither method includes later model layers.
"""

from __future__ import annotations
import time, os, statistics, argparse, json, sys
from pathlib import Path


def run(a):
    for k in ("OMP", "OPENBLAS", "MKL"):
        os.environ[k + "_NUM_THREADS"] = str(a.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from torch.nn import functional as F
    from neuronkit.cellscan import CellScan

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    rng = torch.Generator().manual_seed(a.seed)

    def draw(*shape):
        return torch.randn(*shape, generator=rng)

    if a.input:
        from safetensors.torch import load_file

        panel = load_file(a.input)
        x, g, u, d, probe, sg, su = [
            panel[k] for k in ("x", "gate", "up", "down", "probe", "sg", "su")
        ]
        if len(x) < a.rows or len(x) != len(probe):
            raise ValueError("incomplete inputs")
        x = x[: a.rows]
        probe = probe[: a.rows]
    else:
        n = a.rows
        w = 96
        h = 192
        x, probe = [F.normalize(draw(n, w)) for _ in range(2)]
        g, u = [draw(h, w).half() for _ in range(2)]
        d = draw(w, h).half()
        sg, su = [0.5 + torch.rand(h, generator=rng) for _ in range(2)]
    shape = (len(x), x.size(1), len(g))
    n, width, h = shape
    if width < 2:
        raise ValueError("need distinct coordinates")
    old = dict(gate=g, up=u, down=d)
    current = {k: v.to(dtype=torch.double, copy=True) for k, v in old.items()}
    X = x.double()
    P = probe.double()
    S, T = sg.double(), su.double()
    m = a.count

    def integers(k):
        return torch.randint(k, (m,), generator=rng)

    def mixed(weights):
        top = weights.abs().topk(min(64, len(weights))).indices
        values = integers(len(weights))
        values[::2] = top[integers(len(top))[::2]]
        return values

    route = mixed(((X @ current["up"].T) * T * (P @ current["down"])).abs().mean(0))
    src = mixed(X.abs().mean(0))
    dst = mixed(P.abs().mean(0))
    extra = (src + 1 + integers(width - 1)) % width
    incoming = integers(width)

    def edit(name, row, col):
        std = current[name].std()
        first = old[name][row, col]
        value = (
            first.double()
            + std
            * draw(*row.shape)
            * torch.tensor([1.0, 6.0, 12.0, 24.0])[torch.arange(m) % 4, None]
        ).to(first)
        return row, col, first, value

    edits = dict(
        gate=edit("gate", route[:, None].expand(-1, 2), torch.stack([src, extra], 1)),
        up=edit("up", route[:, None], incoming[:, None]),
        down=edit("down", dst[:, None], route[:, None]),
    )

    def full():
        z = F.silu((X @ current["gate"].T) * S) * ((X @ current["up"].T) * T)
        z = z * torch.rsqrt(z.square().sum(1, keepdim=True) + 1.0e-6)
        return ((z @ current["down"].T) * P).sum(1)

    initial = full()

    def dense():
        selected = []
        for j in range(m):
            for k, (r, c, f, v) in edits.items():
                current[k][r[j], c[j]] = v[j].double()
            selected.append(full())
            for k, (r, c, f, v) in edits.items():
                current[k][r[j], c[j]] = f[j].double()
        return torch.stack(selected)

    def compile_cache():
        return CellScan(
            x, g, u, d, probe, scale_gate=sg, scale_up=su, eps=1.0e-6, max_bytes=2 * 1024**3
        )

    def spec():
        return {
            k: (
                torch.arange(m)[:, None].expand_as(r).flatten(),
                r.flatten(),
                c.flatten(),
                v.flatten(),
            )
            for k, (r, c, f, v) in edits.items()
        }

    def batch():
        return cache.joint(spec()).score()

    def exact_one():
        # An optimized per-candidate baseline, reusing the unchanged cache,
        # combining contributions as a scalar update in hidden space.
        r, c, f, v = edits["gate"]
        gu = (v.double() - f.double()) * S[route, None]
        uu = (edits["up"][3] - edits["up"][2].double()).flatten() * T[route]
        dd = (edits["down"][3] - edits["down"][2].double()).flatten()
        z = []
        for k, i in enumerate(route.tolist()):
            delta = gu[k, 0] * cache._x[src[k]] + gu[k, 1] * cache._x[extra[k]]
            nv = F.silu(cache._g[i] + delta) * (cache._u[i] + uu[k] * cache._x[incoming[k]])
            oldval = cache._a[i]
            change = (nv - oldval) * cache._d[i] + nv * dd[k] * cache._p[dst[k]]
            norm = cache._norm + (nv - oldval) * (nv + oldval)
            z.append((cache._z + change) / norm.sqrt())
        return torch.stack(z)

    runs = []
    for j in range(a.repeats + a.warmup):
        data = {}
        outputs = {}
        start = time.perf_counter()
        cache = compile_cache()
        data["setup"] = time.perf_counter() - start
        funcs = [("batch", batch), ("single", exact_one), ("dense", dense)]
        for key, proc in funcs[j % 3 :] + funcs[: j % 3]:
            start = time.perf_counter()
            nrep = a.loop if key == "batch" else 1
            for _ in range(nrep):
                outputs[key] = proc()
            data[key] = (time.perf_counter() - start) / nrep
        result = outputs["batch"].drive
        reference = outputs["dense"]
        torch.testing.assert_close(outputs["single"], result, atol=1.0e-9, rtol=1.0e-7)
        torch.testing.assert_close(reference, result, atol=1.0e-9, rtol=1.0e-7)
        torch.testing.assert_close(full(), initial, atol=0.0, rtol=0.0)
        row = dict(
            seconds=data,
            largest=float((result - reference).abs().max()),
            caution=int(outputs["batch"].uncertain.sum()),
            cases=result.numel(),
            changes=int(((reference > 0) != (initial > 0)).sum()),
            disagreement=int(((result > 0) != (reference > 0)).sum()),
        )
        print(j, row, flush=True)
        if j >= a.warmup:
            runs.append(row)
        cache = None
        del outputs
    med = {k: statistics.median(r["seconds"][k] for r in runs) for k in runs[0]["seconds"]}
    cold = statistics.median(r["seconds"]["batch"] + r["seconds"]["setup"] for r in runs)
    ratios = dict(
        warm=med["dense"] / med["batch"],
        including_setup=med["dense"] / cold,
        single=med["single"] / med["batch"],
    )
    print("ratios", ratios)
    return dict(
        count=m,
        shape=list(shape),
        storage=str(g.dtype),
        arithmetic="float64",
        real=a.input is not None,
        seed=a.seed,
        threads=a.threads,
        warmup=a.warmup,
        repeats=a.repeats,
        loops=a.loop,
        torch=str(torch.__version__),
        runs=runs,
        median=med,
        cold=cold,
        ratios=ratios,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--input", type=Path)
    for name, value in [
        ("count", 96),
        ("repeats", 3),
        ("rows", 24),
        ("threads", 4),
        ("warmup", 1),
        ("seed", 986173),
        ("loop", 8),
    ]:
        ap.add_argument("--" + name, type=int, default=value)
    a = ap.parse_args()
    if (
        a.out.exists()
        or min(a.count, a.repeats, a.rows, a.threads, a.loop) < 1
        or min(a.seed, a.warmup) < 0
    ):
        ap.error("invalid measurement options or output already exists")
    result = run(a)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, allow_nan=False)
