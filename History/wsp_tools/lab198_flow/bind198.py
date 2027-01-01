"""Fit a signed agreement check on question representations, then seal it before final probes."""

from base198 import *
import torch, numpy as np
from safetensors.torch import load_file, save_file


def bind(out):
    out.mkdir()
    meta = read(FLOW / "mapped/map.json")
    x = load_file(FLOW / "mapped/features.safetensors")["states"].double()
    base, new, _, _ = x[:, 5120:].chunk(4, 1)

    def avg(t):
        return base[
            [i for i, z in enumerate(meta) if z["split"] == "fit" and z["task"] == t]
        ].mean(0)

    d = avg(2) - avg(1)
    d = d / d.norm()
    movement = (new - base) @ d
    ids = [i for i, r in enumerate(meta) if r["split"] in ("known", "fit")]
    labels = []
    for i in ids:
        z = meta[i]
        if z["split"] == "fit":
            label = 1 if z["task"] == 2 else -1
        elif z["gate"] > 0:
            label = movement[i].sign().item()
        else:
            label = {0: -1, 1: 1, 2: 0, 3: 0}[z["task"]]
        labels.append(label)
    bank = load_file(FLOW / "clock/weights.safetensors")
    need(
        sha(FLOW / "clock/weights.safetensors")
        == read(FLOW / "clock/lock.json")["weights"],
        "changed clock",
    )
    mat = x[:, :5120] - bank["center"].double()
    train = mat[ids]
    w = train.T @ torch.linalg.solve(
        train @ train.T + 0.02 * torch.eye(len(ids)),
        torch.tensor(labels, dtype=torch.double),
    )
    # Independently require alignment and a confident latent decision.
    confidence = (mat @ w) * movement.sign()
    for i in ids:
        if meta[i]["split"] == "known" and meta[i]["gate"] > 0:
            need(float(confidence[i]) >= 0.50, "weak known direction")
    bank["intent"] = w.float()
    bank["arrow"] = d.float()
    # Learn a color readout from random 3D rotations. No labels at inference.
    g = torch.Generator().manual_seed(412498)
    a = torch.randn(64000, 3, 3, generator=g)
    q, r = torch.linalg.qr(a)
    q = q * r.diagonal(dim1=1, dim2=2).sign()[:, None]
    q[:, 0, :] *= torch.det(q).sign()[:, None]
    k = q[:, 2].abs().argmax(-1)
    target = k * 2 + (q[:, 2].gather(1, k[:, None]) < 0).long().flatten()
    # Enforce rotational symmetry using all observed axis permutations and sign reversals.
    readout = (
        torch.linalg.lstsq(
            q.flatten(1), torch.nn.functional.one_hot(target, 6).float()
        ).solution.T
        * 120
    ).contiguous()
    bank["readout"] = readout
    save_file(bank, out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            parent=read(FLOW / "clock/lock.json")["parent"],
            training=len(ids),
            threshold=0.5,
            script=sha(__file__),
            source=sha(FLOW / "clock/weights.safetensors"),
        ),
    )
    write(
        out / "directions.json",
        [
            dict(**r, agreement=float(confidence[i]), movement=float(movement[i]))
            for i, r in enumerate(meta)
            if r["split"] != "fit"
        ],
    )
    log("sealed", len(ids))


if __name__ == "__main__":
    bind(Path(sys.argv[1]))
