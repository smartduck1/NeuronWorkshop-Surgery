"""Write and reopen equivalent edits under classic and sparse parameter storage.

Includes a single-row baseline (Surgery), FP32 LoRA branch, or the new
before/after coordinate journal. Reports logical file bytes, not block allocation.
Keep experiments local. No trained model is needed.
"""

from __future__ import annotations
import argparse, hashlib, json, statistics, time, tempfile
from pathlib import Path
from solver_call import configure


def run(torch, args, folder, k):
    from wsp_tools.wsp_weight_lab import WeightVersionTree, ModuleDelta
    from neuronkit.graft import Surgery

    def hash_weight(weight):
        return hashlib.sha256(
            memoryview(weight.detach().contiguous().view(torch.uint8).numpy())
        ).hexdigest()

    m, n = args.height, args.width

    def model():
        gen = torch.Generator().manual_seed(1207)
        layer = torch.nn.Linear(n, m, bias=False, device="meta")
        # Dyadic steps ensure both storage formats encode identical writes.
        layer.weight = torch.nn.Parameter(
            torch.randint(-128, 128, (m, n), dtype=torch.int16, generator=gen).half() / 256,
            requires_grad=False,
        )
        return torch.nn.Sequential(layer).eval()

    net = model()
    start = hash_weight(net[0].weight)
    expected = net[0].weight.clone()
    cols = torch.randperm(n, generator=torch.Generator().manual_seed(612))[:k].contiguous()
    rows = torch.randperm(m, generator=torch.Generator().manual_seed(317))[:k].contiguous()
    if args.pattern == "row":
        rows[:] = rows[0]
    ideal = expected[rows, cols]
    targets = [(ideal + (i + 1) * 0.125).half() for i in range(args.steps)]
    expected[rows, cols] = targets[-1]
    want = hash_weight(expected)
    del expected
    path = folder / args.mode
    a = time.perf_counter()
    if args.mode == "journal":
        from neuronkit.ledger import Ledger

        book = Ledger.create(net, path, identity="reproducible coordinate benchmark")
        for i, v in enumerate(targets):
            book.commit({"0.weight": (rows * n + cols, v)}, f"stage {i}", unchecked=True)
    elif args.mode == "factors":
        book = WeightVersionTree(net)
        for i, v in enumerate(targets):
            B = torch.zeros(m, k if args.pattern == "independent" else 1)
            A = torch.zeros(B.size(1), n)
            idx = (
                torch.arange(k)
                if args.pattern == "independent"
                else torch.zeros(k, dtype=torch.long)
            )
            diff = v.float() - net[0].weight[rows, cols].float()
            B[rows, idx] = 1.0
            A[idx, cols] = diff
            book.commit_deltas(f"stage {i}", [ModuleDelta("0", B, A)])
        book.save_ledger(path)
    elif args.mode == "slices":
        path.mkdir()
        for i, v in enumerate(targets):
            r = rows.unique()
            W = net[0].weight[r].clone()
            W[torch.searchsorted(r, rows), cols] = v
            op = Surgery(net).stage("0.weight", 0, r, W)
            op.save(path / f"{i}.safetensors")
            with torch.no_grad():
                net[0].weight.index_copy_(0, r, W)
    b = time.perf_counter()
    if hash_weight(net[0].weight) != want:
        raise ValueError("different saved target")
    disk = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    files = sum(1 for p in path.rglob("*") if p.is_file())
    clone = model()
    c = time.perf_counter()
    if args.mode == "journal":
        reloaded = Ledger.open(clone, path, identity="reproducible coordinate benchmark")
        reloaded.verify()
    elif args.mode == "factors":
        reloaded = WeightVersionTree(clone)
        reloaded.restore_ledger(path)
        reloaded.verify_current()
    else:
        for i in range(args.steps):
            op = Surgery.load(clone, path / f"{i}.safetensors")
            # Surgery is a temporary operation. Use its verified slices to
            # construct the next study base on the disposable test model.
            with op.trial():
                snapshots = [e.new.clone() for e in op.edits]
            with torch.no_grad():
                for e, w in zip(op.edits, snapshots):
                    clone.get_parameter(e.name).index_copy_(e.axis, e.ids, w)
    d = time.perf_counter()
    if hash_weight(clone[0].weight) != want:
        raise ValueError("reload failed")
    if args.mode != "slices":
        reloaded.rollback(args.steps)
        if hash_weight(clone[0].weight) != start:
            raise ValueError("rollback failed")
    return dict(
        bytes=disk,
        files=files,
        raw_matrix_bytes=2 * m * n,
        create=b - a,
        open=d - c,
        target=want,
        verified=True,
        history=args.mode != "slices",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("mode", choices=["factors", "slices", "journal"])
    p.add_argument("--pattern", choices=["row", "independent"], default="independent")
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--cells", nargs="+", type=int, default=[1, 8, 16, 64])
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if (
        min(a.cells + [a.height, a.width, a.threads, a.steps, a.repeats]) < 1
        or a.warmup < 0
        or max(a.cells) > min(a.height, a.width)
        or a.steps > 8
    ):
        p.error("bad workload")
    _, torch = configure(a)
    import wsp_tools.wsp_weight_lab as source

    if Path(source.__file__).resolve().parent.parent != a.root.resolve():
        raise ValueError("unexpected import")
    result = dict(
        mode=a.mode,
        pattern=a.pattern,
        shape=[a.height, a.width],
        threads=a.threads,
        steps=a.steps,
        warmup=a.warmup,
        repeats=a.repeats,
        records=[],
    )
    for k in a.cells:
        panel = []
        for _ in range(a.warmup + a.repeats):
            with tempfile.TemporaryDirectory() as u:
                item = run(torch, a, Path(u), k)
            panel.append(item)
        panel = panel[a.warmup :]
        if len({z["target"] for z in panel}) != 1:
            raise ValueError("unstable outputs")
        info = dict(cells=k, runs=panel)
        for name in ("bytes", "create", "open"):
            info[name] = statistics.median(z[name] for z in panel)
        result["records"].append(info)
        print(a.mode, k, info["bytes"], round(info["create"], 4), round(info["open"], 4))
    with a.result.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
