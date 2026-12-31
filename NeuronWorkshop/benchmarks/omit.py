"""Compare leave-one-out refitting of the visual forecast linear readout.

Use check_omit.py after running each implementation
on the same inputs with equal repeats and warmup. Disk I/O is outside timing.
Each iteration includes fitting from scratch and producing all predictions.
"""

from __future__ import annotations
import argparse, time, statistics, json, hashlib
from pathlib import Path
from solver_call import configure, make_data


def data(torch, a):
    width = a.width
    x, p, y, w, views, trigger = make_data(torch, a, width, a.count)
    labels = torch.nn.functional.one_hot(y, 4).float()
    return x, labels, views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("primal", "direct", "delete"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=233313)
    p.add_argument("--input", type=Path)
    p.add_argument("--ridge", type=float, default=0.01)
    a = p.parse_args()
    if a.count < 2 or min(a.width, a.repeats, a.threads) < 1 or a.warmup < 0 or a.ridge <= 0:
        p.error("invalid settings")
    np, torch = configure(a)
    from safetensors.torch import save_file
    import neuronkit.forecast as source

    if Path(source.__file__).resolve().parent.parent != a.root.resolve():
        raise ValueError("wrong solver root")
    if a.mode == "delete":
        from neuronkit.refits import Omit
    if a.mode == "direct":
        from neuronkit.systems import RidgeMap
    x, y, probe = data(torch, a)
    indices = torch.arange(len(x))

    def naive():
        miss = []
        panels = []
        for i in range(len(x)):
            keep = indices != i
            if a.mode == "primal":
                w = source._solve(x[keep], y[keep], a.ridge)
            else:
                w = RidgeMap(x[keep].double(), a.ridge, borrowed=True).fit(y[keep])
            miss.append(x[i].to(w) @ w)
            panels.append(probe.to(w) @ w)
        return torch.stack(miss), torch.stack(panels)

    def exact():
        fit = Omit(x, y, ridge=a.ridge)
        v = fit.project(probe)
        return fit.self_predictions(), torch.cat([z for i, z in v.singletons()])

    f = exact if a.mode == "delete" else naive
    a.out.mkdir()
    ns = []
    key = hashlib.sha256(
        x.numpy().tobytes() + y.numpy().tobytes() + probe.numpy().tobytes()
    ).hexdigest()
    config = dict(
        seed=a.seed,
        threads=a.threads,
        real=bool(a.input),
        width=a.width,
        count=a.count,
        probe=len(probe),
        repeat=a.repeats,
        warmup=a.warmup,
        ridge=a.ridge,
        version=torch.__version__,
        key=key,
    )
    with torch.no_grad():
        for i in range(-a.warmup, a.repeats):
            start = time.perf_counter_ns()
            omitted, views = f()
            elapsed = time.perf_counter_ns() - start
            if i >= 0:
                ns.append(elapsed)
            print(i, elapsed / 1.0e6, "ms", flush=True)
            if not torch.isfinite(omitted).all() or not torch.isfinite(views).all():
                raise ValueError("nonfinite")
    save_file(dict(omitted=omitted, views=views), a.out / "predictions.safetensors")
    (a.out / "timing.json").write_text(
        json.dumps(dict(config=config, mode=a.mode, ns=ns), indent=1)
    )
    print("median", statistics.median(ns) / 1.0e6, "ms")


if __name__ == "__main__":
    main()
