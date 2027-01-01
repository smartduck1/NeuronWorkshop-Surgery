"""Protect the union of previously correct decisions with an active set of score inequalities."""

import numpy as np
import torch
from deep_data import arguments
from deep_fit import EDIT, restore_delta, save
from margin_repair import coverage, protect
from study import file_hash, read, store
from verdict import check


def earlier(p, key):
    r = read(p / f"guard-{key}.json")
    truth = r["truth"]
    v = read(p / "guard-preview.json")["panels"][key]
    views = {k: v[k] for k in ("old", "new")}
    if key in ("search", "replication"):
        views.update(read(p / f"{key}-forecast.json")["votes"])
    else:
        pre = read(p / f"{key}-preview.json")
        check(v["items"] == pre["items"], "Changed panel")
        views.update(
            {k: np.argmax(x, axis=1).tolist() for k, x in pre["scores"].items()}
        )
    return views, truth, coverage(views, truth)


def run(a):
    p = a.folder / "transform"
    groups = read(p / "guard-policy.json")["full_runs"]
    data = []
    targets = []
    protection = {}
    sources = {}
    for k in groups:
        info = read(p / f"features-{k}.json")
        h = restore_delta(a.folder, info["record"])
        if data:
            check(torch.equal(data[0]["head"], h["head"]), "Projection mismatch")
        v, y, keep = earlier(p, k)
        check(v["old"] == h["z"].argmax(1).tolist(), "Wrong original")
        targets.extend(np.array(y)[keep].tolist())
        protection[k] = np.where(keep)[0].tolist()
        sources[k] = file_hash(p / f"guard-{k}.json")
        data.append({name: (t if name == "head" else t[keep]) for name, t in h.items()})
    h = {
        k: (data[0][k] if k == "head" else torch.cat([item[k] for item in data]))
        for k in data[0]
    }
    y = torch.tensor(targets)
    choose = h["z"].argmax(1) != y
    choose[: len(protection["search"])] = True
    log = []
    for _ in range(16):
        sub = {k: (v if k == "head" else v[choose]) for k, v in h.items()}
        delta, stats = protect(sub, y[choose].numpy(), margin=0.06, ridge=0.4)
        z = (h["y"] + h["x"] @ delta.T) @ h["head"].T
        lost = z.argmax(1) != y
        count = int(lost.sum())
        check(not (lost & choose).any(), "Enforced constraint changed")
        log.append({"active": int(choose.sum()), "still_lost": count, "solver": stats})
        print(len(targets), len(log), int(choose.sum()), count, flush=True)
        if not count:
            break
        choose |= lost
    check(not count, "Active constraints did not converge")
    entry = save(a.folder, "expanded", {EDIT[-1]: delta})
    store(
        p / "expanded-policy.json",
        {
            "weights": entry,
            "previous": sources,
            "protected": protection,
            "iterations": log,
            "checkpoint": "mix17",
            "fresh": "reference positions 32000 through 34047 after excluding calibration and T5 readout training. The earlier lexical-only control saw these titles. No lexical model is used here.",
        },
    )


if __name__ == "__main__":
    run(arguments(__doc__))
