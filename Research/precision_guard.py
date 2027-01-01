"""Measure round-off damage and rescue selected incoming rows and outgoing columns as a pair."""

import torch
from deep_data import arguments
from pair_scan import after
from pair_trace import direct, material, patch
from study import file_hash, read, store
from verdict import check


def rounded(x, method):
    if method in ("float16", "bfloat16"):
        return x.to(getattr(torch, method)).to(x.dtype)
    if method not in ("int8", "int4"):
        raise ValueError("Unsupported format")
    limit = 127 if method == "int8" else 7
    unit = x.abs().amax(1, keepdim=True) / limit
    return (x / unit.clamp(min=torch.finfo(x.dtype).tiny)).round().clamp(
        -limit, limit
    ) * unit


def selective(w, method, ids):
    wi = rounded(w["wi"], method)
    wo = rounded(w["wo"], method)
    if ids:
        wi[ids] = w["wi"][ids]
        wo[:, ids] = w["wo"][:, ids]
    return wi, wo


def rescue(d, w, method, goal, limit=256):
    """Only protected examples are supplied. The greedy search may leave failures. Always verify the returned weights."""
    a, b = selective(w, method, [])
    head = w["head"]
    exact = torch.relu(d["x"] @ w["wi"].T)
    approx = torch.relu(d["x"] @ a.T)
    org = w["wo"].T @ head.T
    alt = b.T @ head.T
    z = (d["h"] @ head.T + approx @ alt).double()
    picked = []
    remain = torch.ones(a.shape[0], dtype=torch.bool)
    best = None
    log = []
    for _ in range(limit + 1):
        failed = (z.argmax(1) != goal).nonzero().flatten()
        if best is None or len(failed) < best[0]:
            best = (len(failed), picked.copy())
        log.append(len(failed))
        if not len(failed) or not remain.any() or len(picked) >= limit:
            break
        right = goal[failed]
        rival = z[failed].argmax(1)
        deficit = (z[failed, rival] - z[failed, right]).float()
        diff = exact[failed] * (org.T[right] - org.T[rival]) - approx[failed] * (
            alt.T[right] - alt.T[rival]
        )
        # Prefer repairs per unit of remaining deficit. Saturate a repaired case's vote.
        ratio = (diff / (deficit[:, None] + 0.01)).clamp(-1.0, 1.0)
        utility = ratio.sum(0) + 0.1 * ratio.amax(0)
        utility[~remain] = -torch.inf
        idx = int(utility.argmax())
        remain[idx] = False
        picked.append(idx)
        z += exact[:, idx, None] * org[idx] - approx[:, idx, None] * alt[idx]
    return best[1], log


def run(a):
    f = a.folder
    p = f / "transform"
    torch.set_num_threads(1)
    plan = read(p / "cycle-policy.json")
    parts = {}
    xs = []
    hs = []
    goals = []
    for k in [*plan["guard"], *plan["holdout"]]:
        r, w, _ = material(f, k)
        parts[k] = r
        if k in plan["guard"]:
            ids = plan["guard"][k]
            xs.append(r["x"][ids])
            hs.append(r["h"][ids])
            v = read(p / f"cycle-after-{k}.json")["votes"]
            goals.extend(v[i] for i in ids)
    for tag in ("joint", "pair", "cycle"):
        w = after(w, patch(f, tag))
    protect = {"x": torch.cat(xs), "h": torch.cat(hs)}
    goal = torch.tensor(goals)
    check(
        torch.equal(direct(protect, w, w["wi"], w["wo"]).argmax(1), goal),
        "Different original choices",
    )
    result = {}
    for method in ("float16", "bfloat16", "int8", "int4"):
        ids, log = rescue(protect, w, method, goal)
        record = {"restored": ids, "trajectory": log}
        for name, group in (("raw", []), ("selective", ids)):
            wi, wo = selective(w, method, group)
            votes = direct(protect, w, wi, wo).argmax(1)
            record[name] = {
                "broken": (votes != goal).nonzero().flatten().tolist(),
                "views": {
                    k: direct(parts[k], w, wi, wo).argmax(1).tolist()
                    for k in plan["holdout"]
                },
            }
        print(
            method,
            len(record["raw"]["broken"]),
            len(ids),
            len(record["selective"]["broken"]),
            flush=True,
        )
        result[method] = record
    store(
        p / "cycle-precision.json",
        {"policy": file_hash(p / "cycle-policy.json"), "limit": 256, "formats": result},
    )


if __name__ == "__main__":
    run(arguments(__doc__))
