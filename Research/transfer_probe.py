"""Distill latent class evidence into small readouts of frozen T5 activations. No label needed to apply them."""

import torch
from deep_data import arguments, batches, digest_items, model, roster, text_for, train_y
from deep_fit import install, restore_delta, save
from depth_probes import apply, views
from study import read, store
from torch.nn import functional as F
from transformer_cascade import TransformerCascade


def extract(a):
    parts = roster(a.folder)
    tok, m, c = model(a.t5)
    fit = read(a.folder / "transform/fit.json")
    install(m, restore_delta(a.folder, fit["parent"]["weights"]))
    for key, items in [
        ("train", parts["reference"][:8192]),
        ("risk", parts["risk"]),
        ("future", parts["future"]),
    ]:
        p = a.folder / f"transform/activations-{key}.json"
        if p.exists():
            continue
        output = []
        for i, b in enumerate(batches(tok, text_for(items), 64)):
            cap = TransformerCascade(m, *b, c)
            output.append(views(cap, b[1]))
            if i % 32 == 0:
                print("Internal representation", key, i * 64, flush=True)
        h = {k: torch.cat([o[k] for o in output]) for k in output[0]}
        cache = save(a.folder, f"cache/activations-{key}", h)
        store(p, {"n": len(items), "items": digest_items(items), "cache": cache})


def train_groups(h, target):
    torch.manual_seed(8256443)
    result = {}
    for k, x in h.items():
        mu = x.mean(0)
        std = x.std(0).clamp_min(0.0001)
        xx = (x - mu) / std
        with torch.enable_grad():
            layer = torch.nn.Linear(x.shape[1], 4)
            opt = torch.optim.LBFGS(
                layer.parameters(), max_iter=70, line_search_fn="strong_wolfe"
            )

            def loss(net=layer, features=xx, solver=opt):
                solver.zero_grad(set_to_none=True)
                z = (
                    F.cross_entropy(net(features), target)
                    + 0.06 * net.weight.square().sum()
                )
                z.backward()
                return z

            opt.step(loss)
        result[k + ".weight"] = (layer.weight.detach().T / std[:, None]) / 5
        result[k + ".bias"] = layer.bias.detach() / 5 - mu @ result[k + ".weight"]
    return result


def run(a):
    extract(a)
    parts = roster(a.folder)

    def cache(k):
        rec = read(a.folder / f"transform/activations-{k}.json")
        items = parts["reference"][:8192] if k == "train" else parts[k]
        if rec["items"] != digest_items(items):
            raise ValueError("Stale activation cache")
        return restore_delta(a.folder, rec["cache"])

    w = train_groups(cache("train"), train_y(a.folder, parts["reference"][:8192]))
    entry = save(a.folder, "internal", w)
    for k in ("risk", "future"):
        out = apply(cache(k), w)
        store(
            a.folder / f"external/{k}-internal.json",
            {
                "items": digest_items(parts[k]),
                "probes": entry,
                "train_n": 8192,
                "scores": {k: v.tolist() for k, v in out.items()},
            },
        )
    print("Frozen probe verified", flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
