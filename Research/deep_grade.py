"""Reveal topic labels only after verifying a common forecast manifest for both unseen splits."""

from deep_data import arguments, digest_items, roster, rows
from study import file_hash, read, store
from verdict import check, grade, joined


def run(a):
    folder = a.folder
    p = folder / "transform"
    sealed = read(p / "sealed.json")
    check(sealed["policy"] == file_hash(p / "policy.json"), "Policy changed")
    policy = read(p / "policy.json")["policy"]
    parts = roster(folder)
    tables = []
    for k in policy["prospective"]:
        f = p / (k + "-forecast.json")
        check(sealed["plans"][k] == file_hash(f), "Changed predictions")
        r = read(f)
        check(
            r["policy"] == sealed["policy"] and r["items"] == digest_items(parts[k]),
            "Wrong panel",
        )
        actual = read(p / f"{k}-actual.json")
        check(
            actual["lock"] == file_hash(p / f"{k}-preview.json")
            and all(not v["mismatch"] for v in actual["endpoints"].values()),
            "Endpoint mismatch",
        )
        tables.append(r)
    if len({t[1] for k in policy["prospective"] for t in parts[k]}) != sum(
        len(parts[k]) for k in policy["prospective"]
    ):
        raise ValueError("Duplicate headline")
    labels = {i: int(label) - 1 for i, _, label in rows(folder, "test")}
    results = []
    for k, table in zip(policy["prospective"], tables, strict=True):
        truth = [labels[i] for i, _ in parts[k]]
        scores = grade(table, truth, policy)
        results.append(scores)
        store(
            p / f"{k}-scored.json",
            {"lock": file_hash(p / "sealed.json"), "scores": scores},
        )
    d = joined(tables, results, policy)
    store(p / "outcome.json", {"lock": file_hash(p / "sealed.json"), "results": d})
    print(d["n"], d["base"], d["plans"], flush=True)
    for k, m in d["methods"].items():
        print(k, m["matrix"], m["loss"], m["gain"], m["brier"])


if __name__ == "__main__":
    run(arguments(__doc__))
