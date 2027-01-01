"""Repair one shared pair of matrices with trace-specific rival margins and a hard union of protected outputs."""

import torch
from cycle_inputs import fresh
from deep_data import arguments, digest_items, train_y
from deep_fit import save
from joint_capture import blocks
from joint_fit import IN, OUT, constrain, train
from pair_inputs import panels
from pair_scan import after
from pair_trace import direct, material, patch
from pair_transfer import eligible
from study import file_hash, read, store
from verdict import check


def union(p, k):
    stock = read(p / f"pair-stock-{k}.json")["votes"]
    seen = [stock]
    if k in ("pblind", "publisher"):
        y = read(p / f"pair-grade-{k}.json")["truth"]
        seen.extend(
            read(p / f"pair-base-{tag}-{k}.json")["votes"]
            for tag in ("joint", "cautious")
        )
    else:
        y = read(p / f"joint-stock-{k}.json")["truth"]
    return y, [i for i, t in enumerate(y) if any(v[i] == t for v in seen)]


def all_panels(f):
    return {**blocks(f), **panels(f), "publisher": eligible(f), **fresh(f)}


def run(a):
    f = a.folder
    p = f / "transform"
    original = read(p / "pair-policy.json")
    traces = {}
    refs = {}
    for k in ("pblind", "publisher"):
        name = p / f"pair-after-{k}.json"
        rec = read(name)
        check(rec["grade"] == file_hash(p / f"pair-grade-{k}.json"), "Trace mismatch")
        traces[k] = file_hash(name)
        for case in rec["cases"]:
            refs[k, case["index"]] = case
    ds = all_panels(f)
    guard = {}
    xs, hs, ts, rivals, priorities = [], [], [], [], []
    sources = {}
    n = 0
    for k in [*original["guard"], "pblind", "publisher", "practice", "pstudy", "extra"]:
        d, w, digest = material(f, k)
        check(digest == digest_items(ds[k]), "Input order changed")
        if k in ("practice", "pstudy", "extra"):
            y = train_y(f, ds[k]).tolist()
            ids = list(range(len(y)))
        else:
            y, ids = union(p, k)
            sources[k] = file_hash(p / f"pair-stock-{k}.json")
            check(
                set(original["guard"].get(k, [])) <= set(ids), "Earlier guard missing"
            )
            guard[k] = ids
            n += len(ids)
        xs.append(d["x"][ids])
        hs.append(d["h"][ids])
        ts.extend(y[i] for i in ids)
        for i in ids:
            r = refs.get((k, i))
            if r and r["votes"][0] == y[i]:
                # Counterfactual rival from the failed joint edit. Upweight failures invisible to addition.
                rivals.append(r["votes"][3])
                priorities.append(1.5 if r["linear"] == y[i] else 1.0)
            else:
                rivals.append(y[i])
                priorities.append(0.0)
    x, h, t = torch.cat(xs), torch.cat(hs), torch.tensor(ts)
    check(len(refs) == sum(v > 0 for v in priorities), "Missing loss")
    mat = after(after(w, patch(f)), patch(f, "pair"))
    scale = torch.cat(
        [
            torch.rsqrt(
                (h[idx] + torch.relu(x[idx] @ mat["wi"].T) @ mat["wo"].T)
                .square()
                .mean(1)
                + 1.0e-6
            )
            for idx in torch.arange(len(x)).split(512)
        ]
    )
    print(
        "Protected",
        n,
        "trace margins",
        sum(v > 0 for v in priorities),
        "practice",
        len(x) - n,
        flush=True,
    )
    result, logs, rounds = train(
        x,
        h,
        scale,
        t,
        n,
        mat,
        conflicts=(torch.tensor(rivals), torch.tensor(priorities)),
    )
    cal, _, key = material(f, "select")
    check(key == digest_items(ds["select"]), "Calibration order")
    y = train_y(f, ds["select"])
    old = direct(cal, mat, mat["wi"], mat["wo"]).argmax(1)
    candidates = []
    settings = []
    for strength in (1.0, 0.75, 0.50):
        cand, history = (result, rounds)
        if strength != 1.0:
            cand, _, history = constrain(
                x, h, t, n, mat, result[IN] * strength, result[OUT] * strength, logs
            )
        z = direct(cal, mat, mat["wi"] + cand[IN], mat["wo"] + cand[OUT])
        pred = z.argmax(1)
        row = {
            "strength": strength,
            "right": int((pred == y).sum()),
            "lost": int(((pred != y) & (old == y)).sum()),
            "gained": int(((old != y) & (pred == y)).sum()),
        }
        print("Calibration", row, flush=True)
        settings.append({**row, "rounds": history})
        candidates.append(cand)
    selected = max(
        range(len(settings)),
        key=lambda i: (
            settings[i]["right"],
            -settings[i]["lost"],
            -settings[i]["strength"],
        ),
    )
    change = candidates[selected]
    entry = save(f, "cycle-repair", change)
    store(
        p / "cycle-policy.json",
        {
            "weights": entry,
            "parent": file_hash(p / "pair-policy.json"),
            "sources": sources,
            "trace": traces,
            "guard": guard,
            "n": n,
            "margins": sum(v > 0 for v in priorities),
            "epochs": logs,
            "settings": settings,
            "selected": selected,
            "practice": {
                k: digest_items(ds[k])
                for k in ("practice", "pstudy", "extra", "select")
            },
            "holdout": {k: digest_items(ds[k]) for k in ("untouched", "press")},
            "relative": {
                name: float(change[name].norm() / mat[k].norm())
                for name, k in ((IN, "wi"), (OUT, "wo"))
            },
        },
    )
    print("Selected", selected)


if __name__ == "__main__":
    run(arguments(__doc__))
