"""Repeat the local-feedback test with an independent corpus pair and matched vote controls."""

from __future__ import annotations

import json

import torch
from bench import arguments, corpus, report, tests, train
from combined import run
from confirm import PAIR, SEEDS
from votes import collect, fit


def main():
    folder = arguments(__doc__).folder
    d = corpus(folder, pair=PAIR)
    confirm = json.loads((folder / "confirm.json").read_text(encoding="utf-8"))["runs"]
    runs = {}
    for seed in SEEDS:
        base = train(d, seed)
        if tests(base, d) != confirm[str(seed)]["base"]:
            raise ValueError("Base model metrics changed during repeat")
        r = run(base, d, seed)
        bundle = list(collect(base, d, seed))
        # Shuffle only +/- labels. Position, rate, head mask and silent events stay matched.
        v = bundle[3].clone()
        seen = v != 0
        perm = torch.randperm(
            int(seen.sum()), generator=torch.Generator().manual_seed(seed + 723)
        )
        v[seen] = v[seen][perm]
        bundle[4] = v
        r["local_same_positions"] = fit(
            base, d, seed, bundle, "shuffled", True, 3, 32, replay=True
        )
        r["local_magnitude"] = fit(
            base, d, seed, bundle, "true", False, 3, 32, replay=True
        )
        runs[seed] = r
        print("Transfer", seed, flush=True)
    report(folder, "transfer", runs)


if __name__ == "__main__":
    main()
