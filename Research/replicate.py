"""Freeze the chosen settings on every remaining untouched headline. Validate in different batch sizes before grading."""

from copy import deepcopy

import torch
from conserved import distribution
from deep_data import arguments, batches, digest_items, real, roster, rows, text_for
from deep_fit import install, restore_delta
from depth_probes import apply, views
from edit_planner import portfolio
from prospective import build, grid, load
from study import file_hash, read, store
from transformer_cascade import TransformerCascade
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    cases = roster(f)["replication"]
    tok, m, c, d = load(a)
    config = read(p / "search-policy.json")
    selected = read(p / "search-forecast.json")["choices"]
    keys = list(dict.fromkeys(["mask00", "mask31", *selected.values()]))
    w = restore_delta(f, config["weights"])
    belief = []
    votes = {k: [] for k in keys}
    for b in batches(tok, text_for(cases), 16):
        cap = TransformerCascade(m, *b, c)
        belief.extend(
            distribution(apply(views(cap, b[1]), w), config["internal"]).tolist()
        )
        for k in keys:
            votes[k].extend(cap.preview(build(d, grid()[k]))[:, 0].argmax(1).tolist())
    predictions = portfolio(votes, belief)
    forecast = p / "replication-forecast.json"
    store(
        forecast,
        {
            "items": digest_items(cases),
            "lock": file_hash(p / "search-forecast.json"),
            "votes": votes,
            "belief": belief,
            "scores": predictions,
        },
    )
    print(
        "Locked replication",
        file_hash(forecast),
        {k: round(v["net"], 2) for k, v in predictions.items()},
        flush=True,
    )
    validated = {}
    for k in keys:
        test = deepcopy(m)
        install(test, build(d, grid()[k]))
        z = torch.cat([real(test, *b, c) for b in batches(tok, text_for(cases), 29)])
        check(
            bool(torch.isfinite(z).all()) and z.argmax(1).tolist() == votes[k],
            "Cross-batch mismatch at " + k,
        )
        validated[k] = z.argmax(1).tolist()
    labels = {i: int(y) - 1 for i, _, y in rows(f, "test")}
    truth = [labels[i] for i, _ in cases]
    scored = portfolio(validated, [[int(i == y) for i in range(4)] for y in truth])
    store(
        p / "replication-scored.json",
        {
            "lock": file_hash(forecast),
            "actual": validated,
            "truth": truth,
            "scores": scored,
        },
    )
    for k, v in scored.items():
        print(k, v, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
