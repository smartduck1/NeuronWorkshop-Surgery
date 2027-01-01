"""Turn local counterfactuals into shared weight edits and measure the other answers each would break."""

import torch
from deep_data import arguments
from joint_fit import IN, OUT
from pair_scan import after
from pair_trace import components, explain, material, patch
from study import file_hash, read, store
from verdict import check


def restore_groups(d, w, wi, wo, cases):
    z, l, r, u, first, last, proj, change = components(d, w, wi, wo)
    net = last[:, :, None] * (proj + change) - first[:, :, None] * proj
    active = z + l + r + u
    result = []
    for row in cases:
        i = row["index"]
        a, _b, _c, t = row["votes"]
        scores = net[i, :, a] - net[i, :, t]
        ids = scores.argsort()[:16]
        trial = (active[i] - net[i, ids].cumsum(0)).argmax(1)
        hit = (trial == a).nonzero().flatten()
        if len(hit):
            result.append({"index": i, "ids": ids[: int(hit[0]) + 1].tolist()})
    return result


def apply_groups(d, w, wi, wo, groups):
    """Subtract a group's full output shift from every row. No activations are disabled."""
    base, l, r, u, first, last, proj, change = components(d, w, wi, wo)
    current = base + l + r + u
    out = []
    for g in groups:
        ids = g["ids"]
        score = (
            current - last[:, ids] @ (proj + change)[ids] + first[:, ids] @ proj[ids]
        )
        out.append(score.argmax(1))
    return torch.stack(out)


def double(d):
    return {k: v.double() if v.is_floating_point() else v for k, v in d.items()}


def run(a):
    f = a.folder
    p = f / "transform"
    ch = patch(f)
    repair = patch(f, "pair")
    rec = read(p / "pair-trace.json")
    truth = read(p / "joint-stock-reserve2.json")["truth"]
    cases = [r for r in rec["cases"] if r["votes"][0] == truth[r["index"]]]
    d, w, _ = material(f, "reserve2")
    joint = double(after(w, ch))
    groups = restore_groups(double(d), double(w), joint["wi"], joint["wo"], cases)
    require_keys = read(p / "pair-policy.json")["guard"]
    stored = {}
    for k in require_keys:
        data, base, _ = material(f, k)
        z = apply_groups(double(data), double(base), joint["wi"], joint["wo"], groups)
        prev = read(p / f"joint-stock-{k}.json")
        y = torch.tensor(prev["truth"])
        correct = torch.tensor(prev["actual"]["joint"]) == y
        old = correct & (z != y)
        recovered = (~correct) & (z == y)
        stored[k] = {"lost": old.sum(1).tolist(), "won": recovered.sum(1).tolist()}
        if k == "reserve2":
            check(
                all(recovered[j, g["index"]] for j, g in enumerate(groups)),
                "Recovery mismatch",
            )
            stored[k]["fixed"] = (
                recovered[:, [r["index"] for r in cases]].sum(1).tolist()
            )
    for j, g in enumerate(groups):
        g["lost"] = sum(v["lost"][j] for v in stored.values())
        g["won"] = sum(v["won"][j] for v in stored.values())
        g["fixed"] = stored["reserve2"]["fixed"][j]
    store(
        p / "pair-local.json",
        {
            "trace": file_hash(p / "pair-trace.json"),
            "groups": groups,
            "by_panel": stored,
        },
    )
    print(
        "Local reversals",
        len(groups),
        "loss-free",
        sum(g["lost"] == 0 for g in groups),
        "minimum collateral",
        min(g["lost"] for g in groups),
        "most restored",
        max(g["fixed"] for g in groups),
        flush=True,
    )
    for k in ("pblind", "publisher"):
        d, w, _ = material(f, k)
        base = after(w, ch)
        z = read(p / f"pair-preview-{k}.json")["scans"]["repair+repair"]
        y = read(p / f"pair-grade-{k}.json")["truth"]
        v = read(p / f"pair-preview-{k}.json")["scans"]["s100+s100"]["both"]
        rows, votes = explain(
            d, base, base["wi"] + repair[IN], base["wo"] + repair[OUT]
        )
        check(
            votes == [v, z["left"], z["right"], z["both"]],
            "Attribution disagrees with fresh replay",
        )
        failures = [r for r in rows if v[r["index"]] == y[r["index"]]]
        store(
            p / f"pair-after-{k}.json",
            {"grade": file_hash(p / f"pair-grade-{k}.json"), "cases": failures},
        )
        print("Post-test loss traces", k, len(failures), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
