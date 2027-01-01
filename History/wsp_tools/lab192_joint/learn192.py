"""Learn continuous speech conditioning and factor the 100 pointwise channel maps through the host FFN tensors."""

from common192 import *
from safetensors.torch import load_file, save_file
from safetensors import safe_open
import torch
import torch.nn.functional as F
from machine192 import release


@torch.no_grad()
def fit(file, teacher, out):
    d = load_file(file, device="cuda")
    with safe_open(file, framework="pt") as f:
        meta = f.metadata()
    with safe_open(teacher / "train-only.safetensors", framework="pt") as f:
        need(f.metadata()["abc"] == meta["alphabet"], "invalid alphabet")
    dest = load_file(teacher / "train-only.safetensors", device="cuda")["target"]
    y = d["labels"]
    need(len(y) == 224 and y.shape[1] == 64, "calibration split")
    train = y[:192].flatten()
    valid = y[192:].flatten()
    metrics = {}
    matrices = {}
    preds = []

    def assess(z):
        truth = dest[valid]
        near = (F.normalize(z) @ F.normalize(dest).T).argmax(-1)
        return dict(
            relative=float((z - truth).norm() / truth.norm()),
            correct=int((near == valid).sum()),
            total=len(valid),
            cosine=float(F.cosine_similarity(truth, z).mean()),
        )

    for j in range(4):
        h = d["features"][:, j].reshape(-1, 2560).float()
        x = h[: len(train)]
        g = x.T @ x
        b = x.T @ dest[train]
        metric = []
        for lam in [0.0001, 0.01, 0.1, 0.5]:
            k = g.clone()
            k.diagonal().add_(lam)
            op = torch.cholesky_solve(b, torch.linalg.cholesky(k))
            p = h[len(train) :] @ op
            metric.append(dict(lam=lam, **assess(p)))
            if len(metric) == 1 or metric[-1]["relative"] < min(
                r["relative"] for r in metric[:-1]
            ):
                winner = op
                best = p
        metrics[str(j)] = metric
        matrices["speech.read." + str(j)] = winner.cpu().contiguous()
        preds.append(best)
        print(j, min(metric, key=lambda r: r["relative"]), flush=True)
    for name, mix in [
        ("deep", [0, 0, 0, 1]),
        ("loops", [0, 0.5, 0.5, 0]),
        ("early", [1, 0, 0, 0]),
        ("all", [0.5, 0.2, 0.2, 0.1]),
        ("blend", [0.8, 0.08, 0.08, 0.04]),
    ]:
        metrics[name] = assess(sum(s * m for s, m in zip(preds, mix)))
        print(name, metrics[name], flush=True)
    save_file(matrices, out / "links.safetensors", metadata=meta)
    write(out / "depth.json", metrics)


@torch.no_grad()
def fold(folder, body, out):
    plan = read(body / "program.json")
    weights = load_file(body / "body.safetensors")
    parent = read(folder / "experiment.json")["model"]
    stats = []
    torch.backends.cuda.matmul.allow_tf32 = False
    with safe_open(folder / "model.safetensors", framework="pt") as file:
        for name, branch in plan.items():
            pairs = [
                r for r in branch["steps"] if r[0] == "Conv" and "pwconv" in r[2][1]
            ]
            need(len(pairs) % 2 == 0, "odd pair")
            for index, row in enumerate(pairs):
                _, attr, src, dest = row
                key = branch["constant"][src[1]]
                need(
                    key in weights
                    and attr["group"] == 1
                    and attr["kernel_shape"] == [1]
                    and attr["strides"] == [1]
                    and not any(attr["pads"]),
                    "non-pointwise",
                )
                w = weights.pop(key)[:, :, 0].cuda().float()
                up = index % 2 == 0
                need(
                    ("pwconv1." if up else "pwconv2.") in src[1],
                    "unexpected projection order",
                )
                j = {"length": 1, "text": 7, "flow": 1, "wave": 25}[name] + index // 2
                kind = "up" if up else "down"
                n = max(w.shape)
                a = file.get_tensor(
                    f"backbone.layers.{2 * j + 1}.mixer.{kind}_proj.weight"
                )
                h = (a[:n] if up else a[:, :n].T).contiguous().cuda().float()
                target = w if up else w.T
                gram = h @ h.T
                # Minimum norm right inverse followed by two iterative residual corrections.
                chol = torch.linalg.cholesky(gram)

                def solve(v):
                    return h.T @ torch.cholesky_solve(v, chol)

                partner = solve(target)
                for _ in range(2):
                    partner += solve(target - h @ partner)
                err = float((target - h @ partner).norm() / target.norm())
                gain = float(partner.norm() / target.norm())
                need(err < 0.0001 and gain < 30, "operator transfer unstable")
                weights[key] = partner.cpu().contiguous()
                stats.append(
                    dict(name=name, block=j, up=up, channels=n, residual=err, gain=gain)
                )
                row[0] = "Joint"
                row[1] = dict(block=j, up=up, channels=n)
            print(
                "bound", name, len(pairs), max(q["residual"] for q in stats), flush=True
            )
    need(len(stats) == 100, "missing transfers")
    weights.update(load_file(out / "links.safetensors"))
    save_file(weights, out / "joint.safetensors", metadata={"parent": parent})
    write(out / "program.json", plan)
    write(
        out / "sharing.json",
        dict(
            parent=parent,
            stats=stats,
            weights=sha(out / "joint.safetensors"),
            program=sha(out / "program.json"),
        ),
    )


if __name__ == "__main__":
    file, folder, body, out = (Path(p) for p in sys.argv[1:])
    out.mkdir()
    fit(file, body, out)
    fold(folder, body, out)
