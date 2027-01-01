"""Freeze the coupled update and compare to stock execution. Reserve outcomes are opened only at the end."""

import torch
from deep_data import arguments, batches, digest_items, real, text_for, train_y
from deep_fit import install, restore_delta
from joint_capture import blocks
from joint_fit import IN, OUT
from prospective import build, grid, load
from retention_audit import paired
from study import file_hash, read, store
from verdict import check


def freeze(a):
    f = a.folder
    p = f / "transform"
    cfg = read(p / "joint-policy.json")
    plans = {
        k: restore_delta(f, read(p / f"{k}-policy.json")["weights"])
        for k in ("guard", "expanded", "joint")
    }
    options = {}
    for k in [*cfg["guard"], "reserve2"]:
        meta = read(p / f"joint-input-{k}.json")
        data = restore_delta(f, meta["record"])
        mat = restore_delta(f, meta["model"])
        votes = {"cautious": data["votes"].tolist()}
        for name, delta in plans.items():
            if k != "reserve2" and name != "joint":
                continue
            wi = mat["wi"] + delta.get(IN, 0.0)
            wo = mat["wo"] + delta[OUT]
            z = (data["h"] + torch.relu(data["x"] @ wi.T) @ wo.T) @ mat["head"].T
            votes[name] = z.argmax(1).tolist()
        options[k] = {"items": meta["items"], "votes": votes}
    store(
        p / "joint-preview.json",
        {"lock": file_hash(p / "joint-policy.json"), "panels": options},
    )
    return plans, options


def run(a):
    f = a.folder
    p = f / "transform"
    plans, choices = freeze(a)
    ds = blocks(f)
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    keys = [IN, OUT]
    params = dict(m.named_parameters())
    old = {k: params[k].clone() for k in keys}

    def reset(patch):
        for k, v in old.items():
            params[k].copy_(v)
        install(m, patch)

    header = read(p / "joint-policy.json")
    reset(plans["joint"])
    for k, rec in choices.items():
        dest = p / f"joint-stock-{k}.json"
        if dest.exists():
            continue
        check(rec["items"] == digest_items(ds[k]), "Position drift")
        data = list(batches(tok, text_for(ds[k]), 39))
        actual = {}
        labels = (
            ("joint", "cautious", "guard", "expanded")
            if k == "reserve2"
            else ("joint",)
        )
        for name in labels:
            if k == "reserve2":
                reset(plans.get(name, {}))
            votes = torch.cat([real(m, *b, c) for b in data])
            check(
                bool(votes.isfinite().all())
                and votes.argmax(1).tolist() == rec["votes"][name],
                "Candidate verification mismatch",
            )
            actual[name] = votes.argmax(1).tolist()
        y = (
            train_y(f, ds[k]).tolist()
            if k == "reserve2"
            else read(p / ("novel-scored.json" if k == "novel" else f"guard-{k}.json"))[
                "truth"
            ]
        )
        scores = {
            name: paired(rec["votes"]["cautious"], z, y) for name, z in actual.items()
        }
        if k in header["guard"]:
            check(
                all(actual["joint"][i] == y[i] for i in header["guard"][k]),
                "A protected answer changed",
            )
        store(
            dest,
            {
                "lock": file_hash(p / "joint-preview.json"),
                "actual": actual,
                "truth": y,
                "scores": scores,
            },
        )
        print(k, scores, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
