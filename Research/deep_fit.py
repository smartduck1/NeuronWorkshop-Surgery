"""Train deltas through cached decoder suffixes. Inputs are training headlines only."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from deep_data import arguments, batches, digest_items, model, roster, text_for, train_y
from safetensors.torch import load_file, save_file
from study import file_hash, store
from torch.nn import functional as F
from transformer_cascade import TransformerCascade


def path(block, component):
    return f"decoder.block.{block}.layer.{component}.weight"


LAST = path(5, "2.DenseReluDense.wo")
EDIT = (
    path(1, "1.EncDecAttention.q"),
    path(2, "2.DenseReluDense.wo"),
    path(3, "1.EncDecAttention.o"),
    path(4, "2.DenseReluDense.wi"),
    LAST,
)


def digest(t):
    import hashlib

    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def save(folder, tag, deltas):
    dst = folder / f"transform/{tag}.safetensors"
    dst.parent.mkdir(parents=True, exist_ok=True)
    x = {k: t.detach().contiguous().clone() for k, t in deltas.items()}
    if not all(torch.isfinite(v).all() for v in x.values()):
        raise ValueError("Nonfinite delta")
    if dst.exists():
        old = load_file(str(dst))
        if old.keys() != x.keys() or any(
            not torch.equal(old[k], v) for k, v in x.items()
        ):
            raise FileExistsError(dst)
    else:
        with TemporaryDirectory(dir=dst.parent) as tmp:
            file = Path(tmp) / "candidate"
            save_file(x, str(file))
            file.rename(dst)
    return {"file": dst.relative_to(folder).as_posix(), "sha256": file_hash(dst)}


def restore_delta(folder, r):
    p = (folder / r["file"]).resolve()
    if not p.is_relative_to(folder.resolve()) or r["sha256"] != file_hash(p):
        raise ValueError("Delta path or hash")
    return load_file(str(p))


@torch.no_grad()
def install(m, updates):
    params = dict(m.named_parameters())
    for k, d in updates.items():
        if k not in params or params[k].shape != d.shape or not torch.isfinite(d).all():
            raise ValueError("Wrong target")
    for k, d in updates.items():
        params[k].add_(d)


def train(a, tok, m, c, items, tag, paths, epochs, lr):
    y = train_y(a.folder, items)
    caches = []
    for i, b in enumerate(batches(tok, text_for(items))):
        cap = TransformerCascade(m, *b, c)
        caches.append(cap)
        if i % 10 == 0:
            print("Capture", tag, i, flush=True)
    scores = torch.cat([s.before[:, 0] for s in caches])
    print(
        "Before",
        tag,
        float((scores.argmax(1) == y).float().mean()),
        float(F.cross_entropy(scores, y)),
        flush=True,
    )
    params = dict(m.named_parameters())
    with torch.enable_grad():
        deltas = {p: torch.nn.Parameter(torch.zeros_like(params[p])) for p in paths}
        opt = torch.optim.AdamW(
            [
                {"params": [v], "lr": lr * (0.3 if ".q." in p else 1.0)}
                for p, v in deltas.items()
            ],
            weight_decay=0.01,
        )
        rng = torch.Generator().manual_seed(4509)
        logs = []
        for epoch in range(epochs):
            correct = 0
            loss = 0.0
            for idx in torch.randperm(len(caches), generator=rng).tolist():
                out = caches[idx].preview(deltas)[:, 0]
                target = y[idx * 32 : idx * 32 + len(out)]
                objective = F.cross_entropy(out, target)
                opt.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(list(deltas.values()), 1.0)
                opt.step()
                loss += float(objective.detach()) * len(out)
                correct += int((out.argmax(1) == target).sum())
            logs.append(
                {
                    "epoch": epoch + 1,
                    "online_correct": correct,
                    "online_ce": loss / len(y),
                }
            )
            print(tag, logs[-1], flush=True)
    with torch.no_grad():
        out = torch.cat([s.preview(deltas)[:, 0] for s in caches])
    return {
        "tag": tag,
        "n": len(y),
        "data": digest_items(items),
        "parameters": list(paths),
        "log": logs,
        "pre": int((scores.argmax(1) == y).sum()),
        "post": int((out.argmax(1) == y).sum()),
        "weights": save(a.folder, tag, deltas),
    }


def run(a):
    out = a.folder / "transform/fit.json"
    if out.exists():
        return
    tok, m, c = model(a.t5)
    parts = roster(a.folder)
    init = train(a, tok, m, c, parts["base"], "parent", [LAST], 2, 0.001)
    install(m, restore_delta(a.folder, init["weights"]))
    fit = train(a, tok, m, c, parts["update"], "learned", EDIT, 3, 0.00045)
    store(out, {"parent": init, "change": fit, "classes": c.tolist()})


if __name__ == "__main__":
    run(arguments(__doc__))
