"""Precompute all repaired choices before verifying the weight update on full passes in different batches."""

import torch
from deep_data import arguments, batches, digest_items, real, roster, rows, text_for
from deep_fit import EDIT, install, restore_delta
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    ds = roster(f)
    policy = read(p / "guard-policy.json")
    patch = restore_delta(f, policy["weights"])
    plans = {}
    for part in policy["full_runs"]:
        rec = read(p / f"features-{part}.json")
        check(rec["items"] == digest_items(ds[part]), "Wrong items")
        h = restore_delta(f, rec["record"])
        new = h["y"] + h["x"] @ patch[EDIT[-1]].T
        out = new @ h["head"].T
        plans[part] = {
            "items": rec["items"],
            "old": h["z"].argmax(1).tolist(),
            "new": out.argmax(1).tolist(),
        }
    store(
        p / "guard-preview.json",
        {"lock": file_hash(p / "guard-policy.json"), "panels": plans},
    )
    tok, m, c, d = load(a)
    install(m, build(d, grid()[policy["checkpoint"]]))
    install(m, patch)
    for part, v in plans.items():
        dest = p / f"guard-{part}.json"
        if dest.exists():
            continue
        x = torch.cat([real(m, *b, c) for b in batches(tok, text_for(ds[part]), 43)])
        predicted = x.argmax(1).tolist()
        check(
            torch.isfinite(x).all() and predicted == v["new"],
            "Cross batch or execution mismatch",
        )
        truth = {i: int(y) - 1 for i, _, y in rows(f, "test")}
        y = [truth[i] for i, _ in ds[part]]
        scores = {
            "n": len(y),
            "before": sum(u == t for u, t in zip(v["old"], y, strict=True)),
            "right": sum(u == t for u, t in zip(predicted, y, strict=True)),
        }
        for j in [0, 1, 2]:
            scores[["other", "lost", "gained"][j]] = sum(
                (1 if u == t else 2 if w == t else 0) == j and u != w
                for u, w, t in zip(v["old"], predicted, y, strict=True)
            )
        print(part, scores, flush=True)
        store(
            dest,
            {
                "lock": file_hash(p / "guard-preview.json"),
                "actual": predicted,
                "truth": y,
                "scores": scores,
            },
        )


if __name__ == "__main__":
    run(arguments(__doc__))
