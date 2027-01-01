"""Score proposed transformer weight changes from a frozen capture, then record actual end-to-end logits."""

from copy import deepcopy

import torch
from deep_data import arguments, batches, digest_items, model, real, roster, text_for
from deep_fit import digest, install, restore_delta
from study import file_hash, read, store
from transformer_cascade import TransformerCascade


def edits(change):
    return {
        "full": change,
        "lower": {k: t for k, t in change.items() if int(k.split(".")[2]) <= 2},
        "upper": {k: t for k, t in change.items() if int(k.split(".")[2]) >= 3},
        "half": {k: t * 0.5 for k, t in change.items()},
        "strong": {k: t * 1.6 for k, t in change.items()},
        "reverse": {k: -t for k, t in change.items()},
    }


def make_preview(m, c, inputs, plans):
    rows = {kind: [] for kind in ("base", *plans)}
    for b in inputs:
        cap = TransformerCascade(m, *b, c)
        rows["base"].append(cap.before[:, 0])
        for key, d in plans.items():
            rows[key].append(cap.preview(d)[:, 0])
    return {k: torch.cat(v) for k, v in rows.items()}


def run(a):
    folder = a.folder
    fit = read(folder / "transform/fit.json")
    tok, m, c = model(a.t5)
    install(m, restore_delta(folder, fit["parent"]["weights"]))
    change = restore_delta(folder, fit["change"]["weights"])
    plans = edits(change)
    parts = roster(folder)
    for panel in ("risk", "blind", "reserve", "future"):
        dest = folder / f"transform/{panel}-preview.json"
        if dest.exists():
            continue
        items = parts[panel]
        inputs = list(batches(tok, text_for(items)))
        predicted = make_preview(m, c, inputs, plans)
        store(
            dest,
            {
                "plan": file_hash(folder / "transform/fit.json"),
                "items": digest_items(items),
                "votes": {k: digest(t.argmax(1)) for k, t in predicted.items()},
                "scores": {k: v.tolist() for k, v in predicted.items()},
            },
        )
        print(
            "Frozen preview",
            panel,
            {
                k: int((v.argmax(1) != predicted["base"].argmax(1)).sum())
                for k, v in predicted.items()
            },
            flush=True,
        )
    # Independent full pass, including the encoder, for both endpoints of the primary experiment.
    edited = deepcopy(m)
    install(edited, change)
    for panel in ("risk", "blind", "reserve", "future"):
        dest = folder / f"transform/{panel}-actual.json"
        if dest.exists():
            continue
        items = parts[panel]
        inputs = list(batches(tok, text_for(items)))
        path = folder / f"transform/{panel}-preview.json"
        pre = read(path)
        results = {}
        for name, net in [("base", m), ("full", edited)]:
            actual = torch.cat([real(net, *b, c) for b in inputs])
            predicted = torch.tensor(pre["scores"][name])
            results[name] = {
                "votes": digest(actual.argmax(1)),
                "mismatch": int((predicted.argmax(1) != actual.argmax(1)).sum()),
                "maxerr": float((actual - predicted).abs().max()),
            }
            if results[name]["mismatch"]:
                raise ValueError("Incorrect endpoint")
        store(dest, {"lock": file_hash(path), "endpoints": results})
        print("Verified", panel, results, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
