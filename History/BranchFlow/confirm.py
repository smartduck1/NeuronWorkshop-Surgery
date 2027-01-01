"""Independent text pair and seeds. Reuse the exact same retention rule."""

from __future__ import annotations

import torch
from bench import arguments, corpus, report, tests, train
from retention import attempt

SEEDS = (157, 179, 199, 229, 263)
PAIR = ("austen-persuasion", "carroll-alice")


@torch.no_grad()
def changes(before, after, examples):
    logits0 = before(examples[:, 1:-1])
    logits1 = after(examples[:, 1:-1])
    target = examples[:, -1]
    correct0 = logits0.argmax(1) == target
    correct1 = logits1.argmax(1) == target
    return {
        "gains": int((~correct0 & correct1).sum()),
        "losses": int((correct0 & ~correct1).sum()),
        "stayed_correct": int((correct0 & correct1).sum()),
        "stayed_wrong": int((~correct0 & ~correct1).sum()),
    }


def main():
    folder = arguments(__doc__).folder
    d = corpus(folder, pair=PAIR)
    results = {}
    for seed in SEEDS:
        base = train(d, seed)
        row = {"pair": PAIR, "base": tests(base, d)}
        for key, params in {
            "fixed_plain": ("fixed", False, 0),
            "fixed_anchor": ("fixed", False, 3),
            "split_plain": ("split", False, 0),
            "split_all_anchor": ("split", False, 3),
            "split_anchor": ("split", True, 3),
        }.items():
            stats, candidate = attempt(base, d, seed, *params, return_candidate=True)
            stats["changes"] = {
                k: changes(base, candidate, d[k + "_test"]) for k in ("old", "new")
            }
            row[key] = stats
        results[seed] = row
        print("Independent check", seed, "complete", flush=True)
    report(folder, "confirm", results)


if __name__ == "__main__":
    main()
