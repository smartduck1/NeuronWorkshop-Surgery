"""All paired answers and final branch identities are mandatory. Fail closed on absence, duplication, or mismatched parents."""

from base198 import *
from collections import Counter


def metrics(rows):
    result = Counter(
        n=0, was=0, now=0, gained=0, lost=0, protected=0, kept=0, repaired=0
    )
    for r in rows:
        for g, a, b, c in zip(
            r["truth"], r["original"], r["edited"], r["current"], strict=True
        ):
            result.update(
                dict(
                    n=1,
                    was=int(a == g),
                    now=int(c == g),
                    gained=int(c == g != a),
                    lost=int(a == g != c),
                    protected=int(b == g != a),
                    kept=int(c == g == b != a),
                    repaired=int(a == g == c != b),
                )
            )
    return dict(result)


def guard():
    root = FLOW / "resolved"
    need(
        read(root / "lock.json")["previous"]
        == sha(FLOW / "coupled/weights.safetensors"),
        "changed confidence parent",
    )
    lock = read(root / "lock.json")
    need(
        lock["parent"] == read(DORY / "experiment.json")["model"]
        and lock["weights"] == sha(root / "weights.safetensors"),
        "changed model",
    )
    if (FLOW / "verified/transfer.json").exists():
        proof = read(FLOW / "verified/transfer.json")
        need(
            proof["model"] == read(FLOW / "DoryFlowPlus/experiment.json")["model"],
            "pack or transfer proof changed",
        )
        need(
            proof["feedback"]["reports"]
            == {str(p.relative_to(root)): sha(p) for p in root.rglob("*.json")},
            "replay evidence changed",
        )
        need(proof["feedback"]["weights"] == lock["weights"], "branch mismatch")
    original = read(FLOW / "exam/known.json")
    rows = read(root / "known.json")
    for a, b in zip(original, rows, strict=True):
        for name in ["task", "prompt", "truth", "original", "edited", "panel"]:
            need(a[name] == b[name], "changed replay")
    known = metrics(rows)
    target = metrics([r for r in rows if r["task"] == 1 and r["panel"] == "new"])
    last = metrics([r for r in rows if r["panel"] in ("wording", "new_poses")])
    need(
        known["n"] == 16141 and target["protected"] == 251 and last["protected"] == 86,
        "missing target trials",
    )
    results = {"all_replay": known, "original": target, "additional": last}
    for name, n in [
        ("fresh", 1992),
        ("blind", 1992),
        ("extra", 3168),
        ("separate", 3360),
        ("pose", 1536),
        ("replication", 1536),
    ]:
        if name in ["pose", "replication"]:
            x = read(root / (name + ".json"))["rows"]
            before = read(FLOW / "coupled/pose.json")["rows"]
            need(
                [r["prompt"] for r in x] == [r["prompt"] for r in before],
                "wrong questions",
            )
            if name == "pose":
                for prev, r in zip(before, x, strict=True):
                    need(
                        all(prev[k] == r[k] for k in ("truth", "original", "task")),
                        "changed pose",
                    )
                    r["edited"] = prev["current"]
            else:
                seal = lock["new_trial"]
                held = read(root / "replication.json")
                need(
                    held["seed"] == seal["seed"]
                    and held["start"] == seal["start"]
                    and held["start"] >= 64,
                    "wrong replication",
                )

        else:
            old, updated = (
                (FLOW / "exam" / f"{name}.json", root / f"{name}.json")
                if name != "separate"
                else (
                    FLOW / "separate/panel-results.json",
                    root / "separate/panel-results.json",
                )
            )
            a, x = read(old), read(updated)
            if name == "separate":
                a = a["rows"]
                x = x["rows"]
            for prev, r in zip(a, x, strict=True):
                need(
                    all(
                        prev[k] == r[k] for k in ["truth", "original", "prompt", "task"]
                    ),
                    "changed questions",
                )
                r["edited"] = prev["current"]
        need(len(set(r["prompt"] for r in x)) == len(x), "duplicate probe")
        results[name] = metrics(x)
        need(results[name]["n"] == n, "missing cases")
    for name, path in [
        ("all_replay", "known.json"),
        ("fresh", "fresh.json"),
        ("blind", "blind.json"),
        ("extra", "extra.json"),
        ("separate", "separate/panel-results.json"),
    ]:

        def items(base):
            payload = read(base / path)
            return payload["rows"] if isinstance(payload, dict) else payload

        group = items(root)
        for prev, row in zip(items(FLOW / "coupled"), group, strict=True):
            need(
                all(prev[k] == row[k] for k in ("task", "prompt", "truth", "original")),
                "wrong feedback controls",
            )
            row["edited"] = prev["current"]
        results[name + "_vs_feedback"] = metrics(group)
    last_ok = target["kept"] == 251 and last["kept"] == 86 and last["repaired"] == 18
    clean = (
        all(q["lost"] == 0 and q["protected"] == q["kept"] for q in results.values())
        and last_ok
    )
    return dict(
        passed=clean,
        targets_ok=last_ok,
        metrics=results,
        weights=lock["weights"],
        reports={str(p.relative_to(root)): sha(p) for p in root.rglob("*.json")},
    )


if __name__ == "__main__":
    report = guard()
    print(json.dumps(report, indent=2))
    if len(sys.argv) > 1:
        write(Path(sys.argv[1]), report)
    if not report["passed"]:
        sys.exit(3)
