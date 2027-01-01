"""Reinstate original row-column pairs in memory and test the same perturbation on every cached panel."""

from collections import Counter, defaultdict

import torch
from deep_data import arguments
from pair_scan import after
from pair_trace import direct, material, patch
from study import file_hash, read, store
from verdict import check


def undo(base, new, ids):
    # Use dedicated copies. Never alter either checkpoint, even temporarily.
    ids = list(ids)
    if (
        any(
            new[k].ndim != 2
            or new[k].shape != base[k].shape
            or new[k].dtype != base[k].dtype
            for k in ("wi", "wo")
        )
        or new["wi"].shape[0] != new["wo"].shape[1]
        or any(type(i) is not int or not 0 <= i < new["wi"].shape[0] for i in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Invalid channel pair or matrix mismatch")
    wi, wo = new["wi"].clone(), new["wo"].clone()
    wi[ids, :] = base["wi"][ids, :]
    wo[:, ids] = base["wo"][:, ids]
    return wi, wo


def replay(f):
    p = f / "transform"
    torch.set_num_threads(2)
    policy = read(p / "cycle-policy.json")
    source = p / "cycle-witness.json"
    rec = read(source)
    check(rec["policy"] == file_hash(p / "cycle-policy.json"), "Wrong repair")
    cases = rec["panels"]
    singles = {k: [r for r in v if r["reversed"] == 1] for k, v in cases.items()}
    hot = Counter(r["top"][0] for records in singles.values() for r in records)
    chosen = sorted(hot, key=lambda j: (-hot[j], j))[:2]
    check(len(chosen) == 2, "Need two distinct channel pairs")
    variants = [
        {"ids": ids, "panels": {}} for ids in ([chosen[0]], [chosen[1]], chosen)
    ]
    count = 0
    corrections = patch(f), patch(f, "pair"), patch(f, "cycle")
    for k in [*policy["guard"], *policy["holdout"]]:
        d, w, order = material(f, k)
        checkpoint = read(p / f"cycle-after-{k}.json")
        check(order == checkpoint["items"], "Panel mismatch")
        base = after(after(w, corrections[0]), corrections[1])
        new = after(base, corrections[2])
        check(
            direct(d, new, new["wi"], new["wo"]).argmax(1).tolist()
            == checkpoint["votes"],
            "Full replay disagreement",
        )
        by_channel = defaultdict(list)
        for r in singles.get(k, []):
            by_channel[r["top"][0]].append(r)
        for j, rows in by_channel.items():
            part = {t: d[t][[r["index"] for r in rows]] for t in ("x", "h")}
            pred = direct(part, new, *undo(base, new, [j])).argmax(1)
            check(
                pred.tolist() == [r["replacement"] for r in rows],
                "Wrong channel reversal",
            )
            count += len(rows)
        for option in variants:
            votes = direct(d, new, *undo(base, new, option["ids"])).argmax(1)
            option["panels"][k] = votes.tolist()
        print(k, "verified", len(singles.get(k, [])), flush=True)
    store(
        p / "cycle-hotspots.json",
        {"source": file_hash(source), "checked": count, "variants": variants},
    )


if __name__ == "__main__":
    replay(arguments(__doc__).folder)
