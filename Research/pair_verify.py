"""Test forecasts via direct dense suffix interventions. Reveal labels only once both prediction files are locked."""

from deep_data import arguments, digest_items, train_y
from joint_fit import IN, OUT
from pair_baselines import test_panels
from pair_scan import after, proposals
from pair_trace import direct, material, patch
from pair_transfer import labels
from study import file_hash, read, store
from verdict import check


def replay(d, w, edits, scans):
    results = {}
    left = {}
    right = {}
    for name, (a, b) in edits.items():
        left[name] = direct(d, w, w["wi"] + a, w["wo"]).argmax(1).tolist()
        right[name] = direct(d, w, w["wi"], w["wo"] + b).argmax(1).tolist()
    for k, (a, _) in edits.items():
        for j, (_, b) in edits.items():
            if k[0] != j[0]:
                continue
            key = k + "+" + j
            z = direct(d, w, w["wi"] + a, w["wo"] + b)
            both = z.argmax(1).tolist()
            actual = {"left": left[k], "right": right[j], "both": both}
            results[key] = {
                col: [
                    [i, y]
                    for i, (x, y) in enumerate(zip(scans[key][col], v, strict=True))
                    if x != y
                ]
                for col, v in actual.items()
            }
    return results


def run(a):
    f = a.folder
    p = f / "transform"
    plan = read(p / "pair-plan.json")
    new = test_panels(f)
    locks = {k: file_hash(p / f"pair-preview-{k}.json") for k in new}
    store(p / "pair-seal.json", locks)
    old = patch(f)
    change = patch(f, "pair")
    for k, items in new.items():
        rec = read(p / f"pair-preview-{k}.json")
        check(
            rec["plan"] == file_hash(p / "pair-plan.json")
            and digest_items(items) == plan["test"][k] == rec["items"],
            "Inputs changed",
        )
        d, w, _ = material(f, k)
        scans = rec["scans"]
        errors = replay(d, w, proposals(old, plan["order"]), scans)
        errors.update(
            replay(d, after(w, old), {"repair": (change[IN], change[OUT])}, scans)
        )
        count = sum(len(lst) for item in errors.values() for lst in item.values())
        print("Suffix differences", k, count, flush=True)
        check(set(errors) == set(scans), "Incomplete replay")
        store(
            p / f"pair-replay-{k}.json",
            {"seal": file_hash(p / "pair-seal.json"), "errors": errors},
        )
    for k, items in new.items():
        y = train_y(f, items).tolist() if k == "pblind" else labels(f, items)
        store(
            p / f"pair-grade-{k}.json",
            {"replay": file_hash(p / f"pair-replay-{k}.json"), "truth": y},
        )


if __name__ == "__main__":
    run(arguments(__doc__))
