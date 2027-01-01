"""Enforce per-answer retention and verify each frozen comparison, without loading the network."""

from base199 import *
from guard198 import guard


def pairs(rows, old="current", new="candidate", truth="truth"):
    t = {"n": 0, "before": 0, "after": 0, "gained": 0, "lost": 0}
    for r in rows:
        for a, b, g in zip(r[old], r[new], r[truth], strict=True):
            t["n"] += 1
            t["before"] += a == g
            t["after"] += b == g
            t["gained"] += a != g == b
            t["lost"] += a == g != b
    return t


def validate():
    results = {}
    root = STUDY / "final"
    parent = STUDY / "checked/replay"
    lock = read(STUDY / "revisions/refine/draft/lock.json")
    model = read(STUDY / "DoryPrism/experiment.json")
    need(
        guard()["passed"]
        and model["flow_parent"] == ARCHIVE
        and read(root / "identity.json")["model"] == model["model"] == lock["model"],
        "wrong parent",
    )
    need(
        sha(STUDY / "revisions/refine/draft/weights.safetensors") == lock["weights"],
        "edit mismatch",
    )
    for k, n in [
        ("known", 16141),
        ("fresh", 1992),
        ("blind", 1992),
        ("extra", 3168),
        ("separate", 3360),
        ("pose", 1536),
        ("replication", 1536),
        ("novel", 1936),
    ]:
        rows = read(root / f"replay/{k}.json")
        previous = read(parent / (k + ".json"))
        if k != "novel":
            fp = "separate/panel-results.json" if k == "separate" else k + ".json"
            old = read(FLOW / "resolved" / fp)
            old = old if isinstance(old, list) else old["rows"]
            for r, h in zip(rows, old, strict=True):
                need(
                    all(
                        r[f] == h[f]
                        for f in ("prompt", "task", "original", "truth", "current")
                    ),
                    "mismatched trials",
                )
        for r, p in zip(rows, previous, strict=True):
            need(
                all(
                    r[f] == p[f]
                    for f in ("prompt", "task", "original", "truth", "current")
                ),
                "record mismatch",
            )
            r["first"] = p["candidate"]
        t = pairs(rows)
        need(
            t["n"] == n and pairs(rows, "first")["lost"] == 0,
            "lost intermediate answer " + k,
        )
        results[k] = t
        if k == "known":
            for label, num, part in [
                (
                    "target",
                    251,
                    [r for r in rows if r["task"] == 1 and r["panel"] == "new"],
                ),
                (
                    "additional",
                    86,
                    [r for r in rows if r["panel"] in ("wording", "new_poses")],
                ),
            ]:
                gains = pairs(part, "original", "current")
                need(
                    gains["gained"] == num
                    and gains["lost"] == 0
                    and pairs(part)["lost"] == 0,
                    "missing historical win",
                )
                results[label] = pairs(part)
    results["unseen_phrases"] = pairs(read(root / "fresh.json")["rows"])
    need(results["unseen_phrases"]["n"] == 2048, "missing holdout")
    timeline = read(root / "timeline.json")
    ref = read(FLOW / "verified/timeline.json")
    need(ref["targets"] == timeline["targets"], "time split")
    tr = []
    for a, b in zip(ref["samples"], timeline["samples"], strict=True):
        need(a["prompt"] == b["prompt"] and a["t"] == b["t"], "wrong timeline")
        tr.append(
            dict(current=a["words"], candidate=b["words"], truth=ref["targets"][a["t"]])
        )
    results["time"] = pairs(tr)
    new = read(root / "colors/cases.json")
    for r, earlier in zip(new, read(STUDY / "checked/colors/cases.json"), strict=True):
        need(
            all(
                earlier[k] == r[k] for k in ["slot", "base", "prompt", "target", "hard"]
            ),
            "different visual subset",
        )
        r["first"] = earlier["trial"]
    results["color"] = pairs(new, "base", "trial", "target")
    results["color_vs_first"] = pairs(new, "first", "trial", "target")
    for name in ["stress", "reserved"]:
        results[name] = pairs(read(STUDY / f"revisions/refine/{name}.json"))
    for k, q in results.items():
        need(q["n"] and q["lost"] == 0, "new regressions on " + k)
    need(results["color"]["n"] == 2304 and results["time"]["n"] == 1728, "incomplete")
    conv = read(root / "conversation/report.json")
    need(
        conv["model"] == model["model"] and conv["passed"] and not conv["errors"],
        "voice validation failed",
    )
    need(
        not any(z["errors"] for z in read(root / "numbers.json").values()),
        "arithmetic error",
    )
    reports = {str(p.relative_to(root)): sha(p) for p in root.rglob("*.json")}
    checked = dict(
        model=model["model"],
        parent=model["flow_parent"],
        patch=lock["weights"],
        panels=results,
        measurements=reports,
        passed=True,
    )
    if (STUDY / "verified.json").exists():
        need(checked == read(STUDY / "verified.json"), "report changed")
    return checked


if __name__ == "__main__":
    data = validate()
    if len(sys.argv) > 1:
        write(Path(sys.argv[1]), data)
    print(json.dumps(data["panels"], indent=1))
