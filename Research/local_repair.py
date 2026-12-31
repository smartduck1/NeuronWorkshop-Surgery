"""Try a different correction geometry with sparse new hidden neurons, then test a new pair."""

from __future__ import annotations

import torch
from repairs import Extended, both, fit_margins, old_models, windows
from study import (
    BLIND,
    PAIR,
    SEEDS,
    corpus,
    file_hash,
    freeze,
    predict,
    read,
    restore,
    setup,
    store,
)
from union_fit import conflicting

NEW_PAIR = ("chesterton-brown", "melville-moby_dick")
ADDED = 1280


@torch.no_grad()
def prepare(original, cal, seed):
    # Independent of scoring rows, their labels, and the labels of calibration inputs.
    # Random dense bridges cover both halves. Only their outputs will be fitted.
    with torch.random.fork_rng():
        torch.manual_seed(7291 + seed)
        new = Extended(320 + ADDED, 32)
    new.embed.load_state_dict(original.embed.state_dict())
    new.a.weight[:320, :256].zero_()
    new.a.weight[:320, 256:].copy_(original.a.weight)
    new.a.bias[:320].copy_(original.a.bias)
    new.b.weight[:, :320].copy_(original.b.weight)
    new.b.bias.copy_(original.b.bias)
    pre = new.embed(cal).flatten(1) @ new.a.weight[320:].T
    new.a.bias[320:].copy_(-torch.quantile(pre, 0.92, dim=0))
    return new.eval()


@torch.no_grad()
def fit(folder, seed):
    original, base = old_models(folder, seed)
    record = read(folder / f"union/{seed}/results.json")["checkpoint"]
    x, y = windows(folder, PAIR, 32)
    reference, _ = windows(folder, PAIR, 32, "calibration")
    before = predict(original, x[:, -16:])
    adapted = predict(base, x[:, -16:])
    prior = predict(restore(folder, record), x[:, -record["context"] :])
    # Include even the incidental new wins of the previous repair.
    required = prior.argmax(1) == y
    if conflicting(x, y, required):
        raise ValueError("Ambiguous repair target")
    m = prepare(base, reference, seed)
    h = m.hidden(x[required])[:, 320:].numpy()
    cal = m.hidden(reference)[:, 320:].numpy()
    delta, diag = fit_margins(
        h, adapted[required].numpy().astype("float64"), y[required].numpy(), cal
    )
    m.b.weight[:, 320:].copy_(torch.from_numpy(delta).float())
    if not torch.equal(m.b.weight[:, :320], base.b.weight):
        raise ValueError("Original readout changed")
    ckpt = freeze(folder, m, f"local/{seed}/checkpoint")
    ckpt["context"] = 32
    model = restore(folder, ckpt)
    result = {}
    for batch in (1024, 31, 1):
        z = predict(model, x, batch)
        if (required & (z.argmax(1) != y)).any():
            raise ValueError("A protected answer was lost")
        result[str(batch)] = both(before, adapted, z, y)
    return {
        "checkpoint": ckpt,
        "fit": diag,
        "batches": result,
        "kept": int(required.sum()),
        "active_calibration_fraction": float((cal != 0).mean()),
    }


def run(folder):
    corpus(folder, pair=PAIR)
    ledger = {}
    for seed in SEEDS:
        target = folder / f"local/{seed}/results.json"
        if not target.exists():
            result = fit(folder, seed)
            store(target, result)
            print("Preserved", seed, result["kept"], flush=True)
        h = read(folder / f"history/{seed}/manifest.json")["entries"]
        ledger[str(seed)] = {
            "original": h[0],
            "anchor": h[-1],
            "union": read(folder / f"union/{seed}/results.json")["checkpoint"],
            "local": read(target)["checkpoint"],
        }
    lock = folder / "evaluation/local-lock.json"
    store(
        lock,
        {
            "pairs": [BLIND, NEW_PAIR],
            "models": ledger,
            "criterion": "Count gains and losses vs anchor on both pairs",
        },
    )
    out = {}
    for label, pair in (("earlier", BLIND), ("fresh", NEW_PAIR)):
        scores = {}
        for seed, nodes in ledger.items():
            z = {}
            for key, item in nodes.items():
                x, y = windows(folder, pair, item.get("context", 16))
                z[key] = predict(restore(folder, item), x)
            scores[seed] = {
                name: both(z["original"], z["anchor"], p, y) for name, p in z.items()
            }
        out[label] = scores
    store(folder / "evaluation/local.json", {"lock": file_hash(lock), "results": out})


if __name__ == "__main__":
    run(setup(__doc__))
