"""Consolidate the union of prior wins, including transient ones, before opening new panels."""

from __future__ import annotations

import torch
from repairs import CONTEXTS, both, extend, train_head, windows
from study import (
    PAIR,
    SEEDS,
    chain_module,
    corpus,
    freeze,
    panels,
    predict,
    read,
    restore,
    setup,
    store,
)
from trace_chain import ancestry


def conflicting(x, y, protected):
    buckets = {}
    for k, t in zip(x[protected].tolist(), y[protected].tolist(), strict=True):
        buckets.setdefault(tuple(k), set()).add(t)
    return sum(len(a) > 1 for a in buckets.values())


def reserve_union(folder, seed, d):
    trace, _ = chain_module()
    a = panels(d)
    x, y = a[:, 1:-1], a[:, -1]
    history = ancestry(folder, seed)
    previous = [predict(m, x) for _, m in history]
    root, adapted = previous[0], previous[-1]
    loop = read(folder / f"cycles/{seed}/results.json")["cycles"]
    lineage = read(folder / f"repair/{seed}/results.json")["repairs"]
    for item in loop:
        for branch in ("fixed", "clean", "repeated", "projected"):
            model = restore(folder, item[branch]["checkpoint"])
            previous.append(predict(model, x))
    for entry in lineage:
        f = entry["checkpoint"]
        hx, _ = windows(folder, PAIR, f["context"])
        previous.append(predict(restore(folder, f), hx))
    # Independent agreement with the Workshop evidence rule across all anchor models.
    anchors = [dict(enumerate((z.argmax(1) == y).tolist())) for z in previous]
    wanted = trace.required(anchors)
    mask = torch.zeros(len(y), dtype=torch.bool)
    mask[list(wanted)] = True
    conflicts = {}
    for size in CONTEXTS:
        extended, expected = windows(folder, PAIR, size)
        if not torch.equal(expected, y) or not torch.equal(extended[:, -16:], x):
            raise ValueError("Scoring panel mismatch")
        conflicts[str(size)] = conflicting(extended, y, mask)
        if not conflicts[str(size)]:
            break
    else:
        raise ValueError("Identical contexts still require conflicting decisions")
    champion = extend(history[-1][1], size)
    ref, _ = windows(folder, PAIR, size, "calibration")
    fit = train_head(champion, extended, y, mask, ref)
    ckpt = freeze(folder, champion, f"union/{seed}/all")
    ckpt["context"] = size
    champion = restore(folder, ckpt)
    evidence = {}
    for batch in (1024, 31, 1):
        after = predict(champion, extended, batch)
        keep = trace.retain(anchors, dict(enumerate((after.argmax(1) == y).tolist())))
        evidence[str(batch)] = {
            "required": keep["targets"],
            "missing": len(keep["missing"]),
            "extra": len(keep["extra"]),
            "by_source": both(root, adapted, after, y),
        }
        if keep["missing"] or keep["review"]:
            raise ValueError("Failed a required case. Keep parent.")
    return {
        "checkpoint": ckpt,
        "seed": seed,
        "sources": len(anchors),
        "batches": evidence,
        "conflict_groups": conflicts,
        "fit": fit,
    }


def run(folder):
    d = corpus(folder, pair=PAIR)
    for seed in SEEDS:
        out = folder / f"union/{seed}/results.json"
        if not out.exists():
            r = reserve_union(folder, seed, d)
            store(out, r)
            print(
                seed, r["conflict_groups"], r["batches"]["1024"]["required"], flush=True
            )


if __name__ == "__main__":
    run(setup(__doc__))
