"""Read the frozen transformer's internal states for independent topic evidence, with no held-out labels."""

import torch
from deep_data import arguments, batches, digest_items, model, roster, text_for, train_y
from deep_fit import install, restore_delta, save
from study import read, store
from transformer_cascade import TransformerCascade


def views(cap, mask):
    def pooled(h):
        # Exclude prompt words where possible. The same positions are used on every example.
        weights = mask.clone().float()
        weights[:, :12] = 0
        return (torch.nn.functional.normalize(h, dim=-1) * weights[:, :, None]).sum(
            1
        ) / weights.sum(1, keepdim=True).clamp_min(1)

    return {
        "early": pooled(cap.ref["encoder"][3]),
        "late": pooled(cap.encoder),
        "decoder": torch.nn.functional.normalize(cap.ref["decoder"][4][:, -1], dim=1),
    }


def collect(m, tok, c, items):
    records = []
    for b in batches(tok, text_for(items)):
        cap = TransformerCascade(m, *b, c)
        records.append(views(cap, b[1]))
    return {k: torch.cat([r[k] for r in records]) for k in records[0]}


def train(features, y):
    result = {}
    z = torch.nn.functional.one_hot(y, 4).double()
    for key, x in features.items():
        mean = x.double().mean(0)
        std = x.double().std(0).clamp_min(0.0001)
        h = (x.double() - mean) / std
        weights = torch.linalg.solve(
            h.T @ h + torch.eye(h.size(1), dtype=h.dtype) * len(x) * 0.17,
            h.T @ (z - z.mean(0)),
        )
        result[key + ".weight"] = (weights / std[:, None]).float()
        result[key + ".bias"] = (z.mean(0) - (mean / std) @ weights).float()
    return result


def apply(features, weights):
    return {
        k: (v @ weights[k + ".weight"] + weights[k + ".bias"]) * 5
        for k, v in features.items()
    }


def run(a):
    parts = roster(a.folder)
    tok, m, c = model(a.t5)
    record = read(a.folder / "transform/fit.json")
    install(m, restore_delta(a.folder, record["parent"]["weights"]))
    items = parts["base"] + parts["update"]
    features = collect(m, tok, c, items)
    w = train(features, train_y(a.folder, items))
    meta = save(a.folder, "probes", w)
    print("Internal probes fitted", len(items), flush=True)
    for key in ("risk", "blind", "reserve"):
        items = parts[key]
        f = collect(m, tok, c, items)
        result = apply(f, w)
        store(
            a.folder / f"external/{key}-probes.json",
            {
                "items": digest_items(items),
                "probes": meta,
                "scores": {k: v.tolist() for k, v in result.items()},
            },
        )
        print("Hidden evidence", key, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
