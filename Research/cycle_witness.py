"""Link historical losses and retained gains to isolated matrix interventions and counterfactual channel reversals."""

import torch
from deep_data import arguments
from pair_scan import after
from pair_trace import components, direct, material, patch
from study import file_hash, read, store
from verdict import check


def witness(f, panel):
    p = f / "transform"
    data, w, key = material(f, panel)
    prior = read(p / f"pair-stock-{panel}.json")
    end = read(p / f"cycle-after-{panel}.json")
    check(key == end["items"] == prior["items"], "Mismatched input order")
    y = read(p / f"pair-grade-{panel}.json")["truth"]
    joint = read(p / f"pair-base-joint-{panel}.json")["votes"]
    rows = [i for i, t in enumerate(y) if (joint[i] == t) != (prior["votes"][i] == t)]
    base = after(after(w, patch(f)), patch(f, "pair"))
    new = after(base, patch(f, "cycle"))
    d = {k: data[k][rows] for k in ("x", "h")}
    runs = [
        direct(d, base, u, v).argmax(1).tolist()
        for u, v in (
            (base["wi"], base["wo"]),
            (new["wi"], base["wo"]),
            (base["wi"], new["wo"]),
            (new["wi"], new["wo"]),
        )
    ]
    old_w = {k: m.double() for k, m in base.items()}
    z, left, right, mixed, h, g, proj, shift = components(
        {k: t.double() for k, t in d.items()},
        old_w,
        new["wi"].double(),
        new["wo"].double(),
    )
    joined = z + left + right + mixed
    check(
        runs == [v.argmax(1).tolist() for v in (z, z + left, z + right, joined)],
        "Precision drift",
    )
    out = []
    for j, i in enumerate(rows):
        target = y[i]
        votes = [r[j] for r in runs]
        repaired = target == joint[i]
        rival = votes[0] if repaired else joint[i]
        check(
            votes[3] == target == end["votes"][i]
            and votes[0] == prior["votes"][i]
            and rival != target,
            "Endpoint mismatch",
        )
        gaps = [
            float(t[j, target] - t[j, rival]) for t in (z, left, right, mixed, joined)
        ]
        net = g[j, :, None] * (proj + shift) - h[j, :, None] * proj
        vec = net[:, target] - net[:, rival]
        check(abs(float(vec.sum()) + gaps[0] - gaps[4]) < 1e-5, "Channel sum mismatch")
        order = torch.argsort(vec, descending=True, stable=True)
        # Reversing a path restores both sides together for this case only.
        reversed_scores = joined[j] - net[order].cumsum(0)
        check(
            torch.allclose(reversed_scores[-1], z[j], rtol=1e-8, atol=1e-6),
            "Reversal disagreement",
        )
        fail = (reversed_scores.argmax(1) != target).nonzero().flatten()
        k = int(fail[0]) + 1 if fail.numel() else None

        def path(n, j=j, vec=vec):
            return [int(n), float(h[j, n]), float(g[j, n]), float(vec[n])]

        out.append(
            {
                "index": i,
                "kind": "repaired" if repaired else "retained",
                "target": target,
                "rival": rival,
                "votes": votes,
                "gap": gaps,
                "top": path(order[0]),
                "bottom": path(order[-1]),
                "reversed": k,
                "replacement": int(reversed_scores[k - 1].argmax()) if k else None,
            }
        )
    return out


def run(a):
    p = a.folder / "transform"
    result = {k: witness(a.folder, k) for k in ("pblind", "publisher")}
    store(
        p / "cycle-witness.json",
        {"policy": file_hash(p / "cycle-policy.json"), "panels": result},
    )
    for kind in ("repaired", "retained"):
        group = [r for xs in result.values() for r in xs if r["kind"] == kind]
        print(
            kind,
            len(group),
            "both singles wrong",
            sum(r["target"] not in r["votes"][1:3] for r in group),
            "one-channel sensitivity",
            sum(r["reversed"] == 1 for r in group),
            flush=True,
        )


if __name__ == "__main__":
    run(arguments(__doc__))
