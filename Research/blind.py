"""Freeze the candidate list first. Test each separately on previously unused book endings."""

from __future__ import annotations

import torch
from repairs import both, windows
from study import (
    BLIND,
    SEEDS,
    corpus,
    file_hash,
    panels,
    predict,
    read,
    restore,
    setup,
    store,
)


def lock(folder):
    ledger = {}
    for s in SEEDS:
        history = read(folder / f"history/{s}/manifest.json")
        single = read(folder / f"repair/{s}/results.json")["repairs"]
        final = read(folder / f"union/{s}/results.json")
        loops = read(folder / f"cycles/{s}/results.json")["cycles"][-1]
        ledger[str(s)] = {
            "original": history["entries"][0],
            "anchor": history["entries"][-1],
            "repair16": single[0]["checkpoint"],
            "repair": single[-1]["checkpoint"],
            "union": final["checkpoint"],
            **{
                a: loops[a]["checkpoint"]
                for a in ("fixed", "clean", "repeated", "projected")
            },
        }
    manifest = folder / "evaluation/lock.json"
    store(
        manifest,
        {
            "books": BLIND,
            "models": ledger,
            "criteria": "Each top choice against the next byte, cross entropy, changes from anchor. No branch selection.",
        },
    )
    return read(manifest)["models"], file_hash(manifest)


def run(folder):
    ledger, identity = lock(folder)
    data = corpus(folder, pair=BLIND)
    base = panels(data)
    seen = {}
    for s, models in ledger.items():
        logits = {}
        for name, reference in models.items():
            model = restore(folder, reference)
            x, y = windows(folder, BLIND, reference.get("context", 16))
            if not torch.equal(x[:, -16:], base[:, 1:-1]) or not torch.equal(
                y, base[:, -1]
            ):
                raise ValueError("Prefix mismatch")
            logits[name] = predict(model, x)
        seen[s] = {
            k: both(logits["original"], logits["anchor"], v, y)
            for k, v in logits.items()
        }
        print("Unseen pair", s, "completed", flush=True)
    store(folder / "evaluation/blind.json", {"manifest": identity, "scores": seen})


if __name__ == "__main__":
    run(setup(__doc__))
