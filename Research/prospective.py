"""Precommit a search over decoder interventions. Only the parent model is loaded. No held-out answers or outside classifier."""

import random

from conserved import distribution
from deep_data import arguments, batches, digest_items, model, roster, text_for
from deep_fit import EDIT, install, restore_delta
from depth_probes import apply, views
from edit_planner import plan
from study import file_hash, read, store
from transformer_cascade import TransformerCascade
from verdict import check


def grid():
    r = random.Random(83619757)
    return {
        **{
            f"mask{i:02}": [int(bool(i & (1 << j))) for j in range(5)]
            for i in range(32)
        },
        **{
            f"mix{i:02}": [
                r.choice([-0.5, 0.25, 0.65, 0.9, 1.1, 1.45, 1.8, 2.1]) for j in range(5)
            ]
            for i in range(24)
        },
    }


def build(d, row):
    return {k: d[k] * v for k, v in zip(EDIT, row, strict=True) if v}


def load(a):
    f = a.folder
    tok, m, c = model(a.t5)
    fit = read(f / "transform/fit.json")
    install(m, restore_delta(f, fit["parent"]["weights"]))
    return tok, m, c, restore_delta(f, fit["change"]["weights"])


def run(a):
    f = a.folder
    p = f / "transform"
    cases = roster(f)["search"]
    check(len(cases) == 1536, "Check split")
    key = read(p / "second-policy.json")["models"]["internal"]
    probe = read(f / "external/risk-internal.json")["probes"]
    w = restore_delta(f, probe)
    tok, m, c, d = load(a)
    proposals = grid()
    store(
        p / "search-policy.json",
        {
            "items": digest_items(cases),
            "internal": key,
            "weights": probe,
            "fit": file_hash(p / "fit.json"),
            "parent_policy": file_hash(p / "second-policy.json"),
            "plans": proposals,
            "keys": list(EDIT),
            "criteria": [
                "maximum expected accuracy",
                "maximum expected gains minus twice expected losses",
                "maximum expected accuracy at or below expected losses of full",
            ],
            "primary": "gain",
            "preserve_baseline": "mask31",
        },
    )
    votes = {k: [] for k in proposals}
    belief = []
    for i, b in enumerate(batches(tok, text_for(cases), 64)):
        cap = TransformerCascade(m, *b, c)
        prob = distribution(apply(views(cap, b[1]), w), key)
        belief.extend(prob.tolist())
        for k, row in proposals.items():
            z = cap.preview(build(d, row))
            votes[k].extend(z[:, 0].argmax(1).tolist())
        if i % 3 == 0:
            print("Predicted", len(belief), flush=True)
    r = plan(votes, belief)
    store(
        p / "search-forecast.json",
        {
            "lock": file_hash(p / "search-policy.json"),
            "votes": votes,
            "belief": belief,
            **r,
        },
    )
    print("Committed", file_hash(p / "search-forecast.json"), r["choices"], flush=True)
    for k in dict.fromkeys(["mask31", *r["choices"].values()]):
        print(k, r["scores"][k], flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
