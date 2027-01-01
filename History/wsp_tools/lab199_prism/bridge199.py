"""Closed-form transfer from actual Dory hidden states. This command uses saved activations only."""

from base199 import *
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F


def linear(x, y, lam):
    a = x.double()
    mid = a.mean(0)
    b = y.double()
    target = b.mean(0)
    a = a - mid
    w = (
        torch.linalg.solve(
            a @ a.T + torch.eye(len(x), dtype=torch.double) * lam, b - target
        ).T
        @ a
    )
    return w.float().contiguous(), (target - w @ mid).float().contiguous()


def fit(out):
    out.mkdir()
    meta = read(STUDY / "capture/language.json")
    need(sha(STUDY / "capture/features.safetensors") == meta["sha"], "capture drift")
    raw = load_file(STUDY / "capture/features.safetensors")
    x = raw["queries"]
    data = {}

    def register(name, x, y, lam=0.025):
        w, b = linear(x, y, lam)
        data[name + ".weight"] = w
        data[name + ".bias"] = b
        return lambda h: F.linear(h, w, b)

    bank = read(FLOW / "mapped/map.json")
    z = load_file(FLOW / "mapped/features.safetensors")["states"][:, :5120]
    kinds = [
        (1 if r["task"] == 2 else 0) if r["split"] == "fit" else min(2, r["task"])
        for r in bank
    ]
    q = register("event", z, F.one_hot(torch.tensor(kinds), 3))
    need(q(z).argmax(1).tolist() == kinds, "event fit")
    n = len(meta["train"])
    a, b = x[:n], x[n : n + len(meta["reserved"])]
    labels = torch.tensor([j for s, j in meta["train"]])
    f = register("ask", a, F.one_hot(labels, 6))
    pred = f(b)
    probe = [
        dict(
            text=t,
            answer=int(g.argmax()),
            target=i,
            confidence=round(float(g.max()), 3),
        )
        for (t, i), g in zip(meta["reserved"], pred)
    ]
    y = torch.tensor(meta["labels"])
    st = torch.cat([raw["styles"], raw["cross"] / 32], 1)
    design = register("design", st, F.one_hot(y, 3).flatten(1), 0.025)
    need(
        (design(st).view(-1, 3, 3).argmax(-1) == y).all(),
        "design categories inseparable",
    )
    # Regularise away from temporal shortcuts by adding contrastive time questions.
    info = read(FLOW / "hinge/time.json")
    old = load_file(FLOW / "hinge/time.safetensors")["features"]
    ty = torch.tensor([k for _, k in info["questions"]])
    time = register("time", old, F.one_hot(ty, 3), 0.015)
    need((time(old).argmax(1) == ty).all(), "timeline drift")
    save_file(data, out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            capture=meta["sha"],
            map=sha(FLOW / "mapped/features.safetensors"),
            code=sha(__file__),
            event_inputs=len(z),
            image_questions=n,
            time_used=len(old),
        ),
    )
    write(out / "probe.json", probe)
    print(
        "generalization",
        sum(r["answer"] == r["target"] for r in probe),
        len(probe),
        "failures",
        [r for r in probe if r["answer"] != r["target"]],
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
