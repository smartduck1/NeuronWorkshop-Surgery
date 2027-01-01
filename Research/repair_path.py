"""Trace first score crossings on a line between FFN weights. The RMS denominator cannot change their sign."""

import torch
from deep_data import arguments
from deep_fit import EDIT, restore_delta
from study import file_hash, read, store
from verdict import check


def trace(h, first, second, rows, truth):
    x, y, H = [h[k].double() for k in ("x", "y", "head")]
    d = second.double() - first.double()
    a = (y + x @ first.double().T) @ H.T
    dz = x @ (H @ d).T
    b = a + dz
    records = []
    for i in rows:
        u = int(a[i].argmax())
        v = int(b[i].argmax())
        t = truth[i]
        if (u == t) == (v == t):
            continue
        fixed = v == t
        # First loss when any competitor overtakes the initially correct topic.
        # For recovery, run the same calculation from the correct endpoint backwards.
        start, drift = (b[i], -dz[i]) if fixed else (a[i], dz[i])
        paths = [
            (float((start[t] - start[j]) / (drift[j] - drift[t])), j)
            for j in range(len(start))
            if j != t and drift[j] > drift[t]
        ]
        q, j = min(paths)
        check(-1e-6 <= q <= 1 + 1e-6, "No crossing")
        parts = x[i] * ((H[j] - H[t]) @ d) * (-1 if fixed else 1)
        check(torch.isclose(parts.sum(), drift[j] - drift[t]), "Broken channel sum")
        terms = torch.topk(parts, min(5, parts.numel()))
        records.append(
            {
                "row": i,
                "from": u,
                "to": v,
                "correct": t,
                "competitor": j,
                "fixed": fixed,
                "fraction": 1 - q if fixed else q,
                "margin": float(start[t] - start[j]),
                "erosion": float(parts.sum()),
                "top": list(
                    zip(terms.indices.tolist(), terms.values.tolist(), strict=True)
                ),
            }
        )
    return records


def run(a):
    p = a.folder / "transform"
    plan = read(p / "expanded-policy.json")
    first = restore_delta(a.folder, read(p / "guard-policy.json")["weights"])[EDIT[-1]]
    last = restore_delta(a.folder, plan["weights"])[EDIT[-1]]
    panels = {}
    for k in plan["protected"]:
        h = restore_delta(a.folder, read(p / f"features-{k}.json")["record"])
        r = read(p / f"guard-{k}.json")
        y = r["truth"]
        a1 = trace(h, torch.zeros_like(first), first, range(len(y)), y)
        b1 = trace(h, first, last, range(len(y)), y)
        check(
            sum(not v["fixed"] for v in a1) == r["scores"]["lost"],
            "Bad transition count",
        )
        check(not any(not v["fixed"] for v in b1), "Lost original gains")
        panels[k] = {"first": a1, "second": b1}
        print(k, len(a1), len(b1))
    store(
        p / "paths-repaired.json",
        {"lock": file_hash(p / "expanded-policy.json"), "panels": panels},
    )


if __name__ == "__main__":
    run(arguments(__doc__))
