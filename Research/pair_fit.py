"""Repair one shared pair of matrices with trace-specific rival margins and a hard union of protected outputs."""

import torch
from deep_data import arguments, digest_items, train_y
from deep_fit import save
from joint_capture import blocks
from joint_fit import IN, OUT, constrain, train
from pair_inputs import panels
from pair_trace import direct, material, patch
from study import file_hash, read, store
from verdict import check


def union(p, k):
    old = read(p / f"joint-stock-{k}.json")
    y = old["truth"]
    candidates = list(old["actual"].values())
    if k == "reserve2":
        candidates.extend(read(p / "joint-causes.json")["votes"].values())
    keep = [i for i, t in enumerate(y) if any(v[i] == t for v in candidates)]
    return y, keep


def run(a):
    f = a.folder
    p = f / "transform"
    original = read(p / "joint-policy.json")
    cases = read(p / "pair-trace.json")["cases"]
    refs = {r["index"]: r for r in cases}
    check(
        len(cases) == len(refs)
        and read(p / "pair-trace.json")["source"] == file_hash(p / "joint-causes.json"),
        "Trace integrity",
    )
    ds = {**blocks(f), **panels(f)}
    guard = {}
    xs, hs, ts, rivals, priorities = [], [], [], [], []
    sources = {}
    n = 0
    for k in [*original["guard"], "reserve2", "practice", "pstudy"]:
        d, w, digest = material(f, k)
        check(digest == digest_items(ds[k]), "Input order changed")
        if k in ("practice", "pstudy"):
            y = train_y(f, ds[k]).tolist()
            ids = list(range(len(y)))
        else:
            y, ids = union(p, k)
            sources[k] = file_hash(p / f"joint-stock-{k}.json")
            check(
                set(original["guard"].get(k, [])) <= set(ids), "Earlier guard missing"
            )
            guard[k] = ids
            n += len(ids)
        xs.append(d["x"][ids])
        hs.append(d["h"][ids])
        ts.extend(y[i] for i in ids)
        for i in ids:
            r = refs.get(i) if k == "reserve2" else None
            if r and r["votes"][0] == y[i]:
                # Counterfactual rival from the failed joint edit. Upweight failures invisible to addition.
                rivals.append(r["votes"][3])
                priorities.append(1.5 if r["linear"] == y[i] else 1.0)
            else:
                rivals.append(y[i])
                priorities.append(0.0)
    x, h, t = torch.cat(xs), torch.cat(hs), torch.tensor(ts)
    prior = patch(f)
    mat = {**w, "wi": w["wi"] + prior[IN], "wo": w["wo"] + prior[OUT]}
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
    cal, _, key = material(f, "pcal")
    check(key == digest_items(ds["pcal"]), "Calibration order")
    y = train_y(f, ds["pcal"])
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
    entry = save(f, "pair-repair", change)
    store(
        p / "pair-policy.json",
        {
            "weights": entry,
            "parent": file_hash(p / "joint-policy.json"),
            "sources": sources,
            "trace": file_hash(p / "pair-trace.json"),
            "guard": guard,
            "n": n,
            "margins": sum(v > 0 for v in priorities),
            "epochs": logs,
            "settings": settings,
            "selected": selected,
            "practice": {
                k: digest_items(ds[k]) for k in ("practice", "pstudy", "pcal")
            },
            "holdout": digest_items(ds["pblind"]),
            "relative": {
                name: float(change[name].norm() / mat[k].norm())
                for name, k in ((IN, "wi"), (OUT, "wo"))
            },
        },
    )
    print("Selected", selected)


if __name__ == "__main__":
    run(arguments(__doc__))
