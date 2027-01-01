"""Fit the residual after the early projection with a joint solve across the two recurrent visits, first layer and final state."""

from common192 import *
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F


@torch.inference_mode()
def solve(states, body, fold, out):
    d = load_file(states, device="cuda")
    target = load_file(body / "train-only.safetensors", device="cuda")["target"]
    data = d["features"].transpose(1, 2).reshape(-1, 10240).float()
    y = d["labels"].reshape(-1)
    n = 192 * 64
    train = data[:n]
    truth = target[y[:n]]
    val = data[n:]
    test = target[y[n:]]
    rows = []
    candidates = []
    gram = train.T @ train
    g = train.T @ truth
    torch.backends.cuda.matmul.allow_tf32 = False
    for reg, penalty in [
        (0.01, 1.0),
        (0.05, 2.0),
        (0.05, 10.0),
        (0.01, 40.0),
        (0.003, 8.0),
        (0.001, 100.0),
        (0.0005, 500.0),
    ]:
        m = gram.clone()
        diag = m.diagonal()
        diag[:2560].add_(reg)
        diag[2560:].add_(reg * penalty)
        weight = torch.cholesky_solve(g, torch.linalg.cholesky(m))
        pred = val @ weight
        err = float((pred - test).norm() / test.norm())
        metric = dict(
            reg=reg,
            penalty=penalty,
            relative=err,
            agree=int(
                ((F.normalize(pred) @ F.normalize(target).T).argmax(-1) == y[n:]).sum()
            ),
            cos=float(F.cosine_similarity(test, pred).mean()),
            contributions=[
                float((x @ w).norm() / test.norm())
                for x, w in zip(val.chunk(4, dim=1), weight.chunk(4))
            ],
        )
        print(metric, flush=True)
        if not rows or err < min(r["relative"] for r in rows):
            best = weight
        rows.append(metric)
    need(min(r["relative"] for r in rows) < 0.0763656, "no validation gain")
    out.mkdir()
    save_file(
        {
            "speech.cross." + str(i): w.contiguous().clone().cpu()
            for i, w in enumerate(best.chunk(4))
        },
        out / "calibrated.safetensors",
    )
    write(
        out / "training.json",
        dict(metrics=rows, parent=read(fold / "sharing.json")["parent"]),
    )


if __name__ == "__main__":
    solve(*(Path(x) for x in sys.argv[1:]))
