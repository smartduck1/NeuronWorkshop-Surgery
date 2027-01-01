"""Four interventions, per-channel contributions and replayable reversals at the last ReLU layer."""

import torch
from deep_data import arguments
from deep_fit import restore_delta
from joint_fit import IN, OUT
from study import file_hash, read, store
from verdict import check


def material(f, k):
    meta = read(f / "transform" / f"joint-input-{k}.json")
    return (
        restore_delta(f, meta["record"]),
        restore_delta(f, meta["model"]),
        meta["items"],
    )


def patch(f, stage="joint"):
    return restore_delta(f, read(f / "transform" / f"{stage}-policy.json")["weights"])


def direct(d, w, a, b):
    z = d["h"] + torch.relu(d["x"] @ a.T) @ b.T
    return (z @ w["head"].T) * torch.rsqrt(z.square().mean(1, keepdim=True) + 1.0e-6)


def components(d, w, wi, wo):
    # Work before the shared positive final RMS multiplier. All terms share one unit.
    old = torch.relu(d["x"] @ w["wi"].T)
    new = torch.relu(d["x"] @ wi.T)
    proj = w["wo"].T @ w["head"].T
    shift = (wo - w["wo"]).T @ w["head"].T
    z = d["h"] @ w["head"].T + old @ proj
    return (
        z,
        (new - old) @ proj,
        old @ shift,
        (new - old) @ shift,
        old,
        new,
        proj,
        shift,
    )


def explain(d, w, wi, wo):
    # Attribute in float64, after applying the edits with deployment rounding.
    d = {k: v.double() for k, v in d.items()}
    w = {k: v.double() for k, v in w.items()}
    wi, wo = wi.double(), wo.double()
    z, l, r, u, old, new, proj, shift = components(d, w, wi, wo)
    sums = [z, z + l, z + r, z + l + r + u]
    pred = [s.argmax(1) for s in sums]
    linear = (z + l + r).argmax(1)
    rows = []
    for i, (a, b, c, t) in enumerate(zip(*(p.tolist() for p in pred), strict=True)):
        if a == t:
            continue
        q = proj[:, a] - proj[:, t]
        delta = shift[:, a] - shift[:, t]
        g = new[i] - old[i]
        cols = torch.stack([g * q, old[i] * delta, g * delta], dim=1)
        parts = [float(s[i, a] - s[i, t]) for s in (z, l, r, u)]
        check(
            torch.allclose(
                cols.sum(0), cols.new_tensor(parts[1:]), atol=2.0e-4, rtol=1.0e-4
            ),
            "Channel contributions do not add up",
        )
        final = float(sums[3][i, a] - sums[3][i, t])
        check(abs(final - sum(parts)) < 0.0005, "Wrong signed margin")
        # Reverse both edges of each selected channel in this example, check all rivals.
        net = new[i, :, None] * (proj + shift) - old[i, :, None] * proj
        ids = (net[:, a] - net[:, t]).argsort()[:16]
        replays = (sums[3][i] - net[ids].cumsum(0)).argmax(1)
        restored = (replays == a).nonzero().flatten()
        cross = cols[:, 2].abs().argmax().item()

        def show(j, i=i, cols=cols):
            return [int(j), float(old[i, j]), float(new[i, j]), *cols[j].tolist()]

        rows.append(
            {
                "index": i,
                "votes": [a, b, c, t],
                "linear": int(linear[i]),
                "margin": parts,
                "final": final,
                "opens": int(((old[i] == 0) & (new[i] > 0)).sum()),
                "closes": int(((old[i] > 0) & (new[i] == 0)).sum()),
                "top_cross": show(cross),
                "channels": [show(j) for j in ids[:3].tolist()],
                "reversal": int(restored[0]) + 1 if len(restored) else None,
            }
        )
    return rows, [p.tolist() for p in pred]


def run(a):
    f = a.folder
    p = f / "transform"
    d, w, _ = material(f, "reserve2")
    ch = patch(f)
    rows, v = explain(d, w, w["wi"] + ch[IN], w["wo"] + ch[OUT])
    causes = read(p / "joint-causes.json")["votes"]
    check(all(causes[str(i)] == q for i, q in enumerate(v)), "Different interventions")
    y = read(p / "joint-stock-reserve2.json")["truth"]
    losses = [r for r in rows if r["votes"][0] == y[r["index"]]]
    print(
        "Flips, losses, linear would preserve, linear would hit different rival, local reversal <= 16",
        len(rows),
        len(losses),
        sum(r["linear"] == r["votes"][0] for r in losses),
        sum(r["linear"] not in (r["votes"][0], r["votes"][3]) for r in losses),
        sum(bool(r["reversal"]) for r in losses),
    )
    store(
        p / "pair-trace.json",
        {"source": file_hash(p / "joint-causes.json"), "cases": rows},
    )


if __name__ == "__main__":
    run(arguments(__doc__))
