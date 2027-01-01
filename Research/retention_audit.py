"""Inspect and verify protection, answer-level alarms and the separate Dory and Qwen experiments offline."""

from __future__ import annotations

import math
from collections import Counter
from statistics import median

from reason_grade import summarize as grade_trials
from reason_suite import make
from research import ROOT, call, digest, read, require
from transform_audit import checked_weights, trace_item
from verdict import metrics


def paired(before, after, y):
    require(
        len(before) == len(after) == len(y)
        and all(t in range(4) for t in before + after + y),
        "Unexpected shape or class",
    )
    rows = [
        1 if u == t else 2 if v == t else 0
        for u, v, t in zip(before, after, y, strict=True)
        if u != v
    ]
    return {
        "n": len(y),
        "before": sum(u == t for u, t in zip(before, y, strict=True)),
        "right": sum(u == t for u, t in zip(after, y, strict=True)),
        "other": rows.count(0),
        "lost": rows.count(1),
        "gained": rows.count(2),
    }


def mix(scores, prior, spec):
    z = [0.0] * len(prior)
    for k, w in zip(spec["names"], spec["weights"], strict=True):
        values = (
            scores if k == "independent" else [math.log(max(1e-12, x)) for x in prior]
        )
        for i, v in enumerate(values):
            z[i] += w * v
    u = [math.exp(v - max(z)) for v in z]
    return [v / sum(u) for v in u]


def alarms(p, tag, first, last):
    cfg = read(p / "alarm-plan.json")
    scores = read(p / "alarm-scores.json")
    require(scores["lock"] == digest(p / "alarm-plan.json"), "Changed risk settings")
    a = read(
        p / f"{tag}-preview.json" if tag == "novel" else p / "search-forecast.json"
    )
    y = read(p / f"{tag}-scored.json")["truth"]
    v = a["votes"]
    before, after = v[first], v[last]
    orig = a["belief"]
    views = {"internal": orig}
    for name, rule in cfg["rules"].items():
        views[name] = [mix(z, b, rule) for z, b in zip(scores[tag], orig, strict=True)]
    ids = [i for i, (u, w) in enumerate(zip(before, after, strict=True)) if u != w]
    truth = [1 if y[i] == before[i] else 2 if y[i] == after[i] else 0 for i in ids]
    grades = {}
    for k, view in views.items():
        q = [
            [
                max(0.0, 1 - view[i][before[i]] - view[i][after[i]]),
                view[i][before[i]],
                view[i][after[i]],
            ]
            for i in ids
        ]
        grades[k] = metrics(
            q, truth, {"minimum": cfg["threshold"], "budget": cfg["budget"]}
        )
    risk = sorted(ids, key=lambda i: -orig[i][before[i]])
    review = set(risk[: math.ceil(len(ids) * cfg["budget"])])
    cases = []
    for i, t in zip(ids, truth, strict=True):
        if t != 1:
            continue
        u, w = before[i], after[i]
        top = max(range(4), key=lambda j: orig[i][j])
        r = {
            "row": i,
            "before": u,
            "after": w,
            "reviewed": i in review,
            "old_probability": orig[i][u],
            "mistaken_probability": orig[i][w],
            "source": "old" if u == top else "new" if w == top else "other",
            "combined": views["both"][i][u],
            "independent": views["independent"][i][u],
        }
        if tag == "search":
            r["reversible"] = [
                j + 1 for j in range(5) if v[f"mask{31 - (1 << j):02}"][i] == u
            ]
            r["sufficient"] = [j + 1 for j in range(5) if v[f"mask{1 << j:02}"][i] == w]
        cases.append(r)
    misses = [r for r in cases if r["old_probability"] < cfg["threshold"]]
    diag = {
        "misses": len(misses),
        "group": dict(Counter(r["source"] for r in misses)),
        "high_confidence_wrong": sum(
            r["mistaken_probability"] >= cfg["threshold"] for r in misses
        ),
        "reversible": sum(bool(r.get("reversible")) for r in misses),
        "review_missed": sum(not r["reviewed"] for r in cases),
        "rescored": sum(r["combined"] >= cfg["threshold"] for r in misses),
    }
    return {
        "counts": paired(before, after, y),
        "methods": grades,
        "diagnosis": diag,
        "cases": cases,
    }


def protected(folder):
    p = folder / "transform"
    first = read(p / "guard-policy.json")
    last = read(p / "expanded-policy.json")
    for a in (first, last):
        checked_weights(folder, a["weights"])
    initial = read(p / "guard-preview.json")
    final = read(p / "expanded-preview.json")
    chains = read(p / "paths-repaired.json")
    require(
        initial["lock"] == digest(p / "guard-policy.json")
        and final["lock"] == chains["lock"] == digest(p / "expanded-policy.json"),
        "Guard ledger mismatch",
    )
    out = {}
    for k in first["full_runs"]:
        raw = initial["panels"][k]
        r = read(p / f"guard-{k}.json")
        s = read(p / f"expanded-{k}.json")
        require(
            last["previous"][k] == digest(p / f"guard-{k}.json")
            and r["lock"] == digest(p / "guard-preview.json")
            and s["lock"] == digest(p / "expanded-preview.json"),
            "Unbound predictions",
        )
        old, mid, z, y = raw["old"], raw["new"], s["actual"], r["truth"]
        require(
            r["actual"] == mid
            and final["guesses"][k] == z
            and not s["lost"]
            and r["scores"] == paired(old, mid, y),
            "Wrong stock result",
        )
        if k in ("search", "replication"):
            candidates = read(p / f"{k}-forecast.json")["votes"]
            require(y == read(p / f"{k}-scored.json")["truth"], "Different labels")
        else:
            candidates = {
                name: [max(range(4), key=row.__getitem__) for row in mat]
                for name, mat in read(p / f"{k}-preview.json")["scores"].items()
            }
        orig = [
            i for i, t in enumerate(y) if any(v[i] == t for v in candidates.values())
        ]
        set_orig = set(orig)
        keep = [
            i for i, t in enumerate(y) if t == old[i] or t == mid[i] or i in set_orig
        ]
        require(
            keep == last["protected"][k] and all(z[i] == y[i] for i in keep),
            "Prior win lost",
        )
        for name, u, v in (("first", old, mid), ("second", mid, z)):
            records = chains["panels"][k][name]
            require(
                [r["row"] for r in records]
                == [i for i, t in enumerate(y) if (u[i] == t) != (v[i] == t)],
                "Trace mismatch",
            )
            for rr in records:
                i = rr["row"]
                require(
                    rr["from"] == u[i]
                    and rr["to"] == v[i]
                    and rr["correct"] == y[i]
                    and rr["fixed"] == (v[i] == y[i])
                    and abs(
                        (1 - rr["fraction"] if rr["fixed"] else rr["fraction"])
                        - rr["margin"] / rr["erosion"]
                    )
                    < 1e-5,
                    "Wrong crossing",
                )
        out[k] = {
            "previous": len(orig),
            "required": len(keep),
            "first": paired(old, mid, y),
            "expanded": paired(old, z, y),
            "step": paired(mid, z, y),
        }
        if k == "search":
            require(
                first["protected"] == orig and all(mid[i] == y[i] for i in orig),
                "First repair failed",
            )
            before = candidates["mask00"]
            groups = {}
            for key, choices in candidates.items():
                hits = [i for i, t in enumerate(y) if choices[i] == t != before[i]]
                groups[key] = [len(hits), sum(z[i] == y[i] for i in hits)]
            out[k]["wins"] = groups
    return out


def novel(p):
    a = read(p / "novel-preview.json")
    r = read(p / "novel-scored.json")
    require(
        a["lock"] == digest(p / "expanded-policy.json")
        and a["risk"] == digest(p / "alarm-scores.json")
        and a["items"] == read(p / "alarm-plan.json")["novel"]
        and r["lock"] == digest(p / "novel-preview.json")
        and r["actual"] == a["votes"],
        "Fresh replay mismatch",
    )
    return {
        k: paired(a["votes"]["cautious"], v, r["truth"]) for k, v in a["votes"].items()
    }


def summarize(folder):
    p = folder / "transform"
    profile = {
        "guard": protected(folder),
        "novel": novel(p),
        "rounds": read(p / "expanded-policy.json")["iterations"],
    }
    for k, tag, u, v in [
        ("search", "search", "mask00", "mask31"),
        ("unseen", "novel", "parent", "original"),
        ("final", "novel", "cautious", "expanded"),
    ]:
        profile[k] = alarms(p, tag, u, v)
    paths = read(p / "paths-repaired.json")["panels"]
    lost = [
        r["fraction"]
        for panel in paths.values()
        for r in panel["first"]
        if not r["fixed"]
    ]
    profile["crossings"] = {"n": len(lost), "median": median(lost) if lost else None}
    return profile


def inspect(folder, index):
    info = trace_item(folder, index)
    p = folder / "transform"
    info["diagnosis"] = next(
        (
            item
            for item in alarms(p, "search", "mask00", "mask31")["cases"]
            if item["row"] == index
        ),
        None,
    )
    info["first"] = read(p / "guard-search.json")["actual"][index]
    info["final"] = read(p / "expanded-search.json")["actual"][index]
    info["joint"] = read(p / "joint-stock-search.json")["actual"]["joint"][index]
    info["trace"] = {
        k: next((x for x in seq if x["row"] == index), None)
        for k, seq in read(p / "paths-repaired.json")["panels"]["search"].items()
    }
    return info


def joint(folder):
    p = folder / "transform"
    cfg = read(p / "joint-policy.json")
    checked_weights(folder, cfg["weights"])
    pre = read(p / "joint-preview.json")
    require(
        pre["lock"] == digest(p / "joint-policy.json")
        and pre["panels"]["reserve2"]["items"] == cfg["reserve"],
        "Wrong joint plan",
    )
    totals = {}
    for key, info in pre["panels"].items():
        record = read(p / f"joint-stock-{key}.json")
        require(
            record["lock"] == digest(p / "joint-preview.json"), "Different joint proof"
        )
        y = record["truth"]
        before = info["votes"]["cautious"]
        for name, actual in record["actual"].items():
            require(
                info["votes"][name] == actual
                and record["scores"][name] == paired(before, actual, y),
                "Joint choice or grade drift",
            )
        if key != "reserve2":
            src = p / (
                "novel-scored.json" if key == "novel" else f"expanded-{key}.json"
            )
            require(cfg["sources"][key] == digest(src), "Different guard source")
            expected = read(src)
            if key == "novel":
                require(y == expected["truth"], "Changed novel labels")
                rows = expected["actual"].values()
            else:
                require(
                    y == read(p / f"guard-{key}.json")["truth"],
                    "Changed development labels",
                )
                rows = [expected["actual"]]
            ids = [i for i, t in enumerate(y) if any(row[i] == t for row in rows)]
            require(
                ids == cfg["guard"][key]
                and all(record["actual"]["joint"][i] == y[i] for i in ids),
                "Joint guard failed",
            )
        totals[key] = record["scores"]
    require(
        sum(len(v) for v in cfg["guard"].values()) == cfg["n"], "Bad protected total"
    )
    return {
        "n": cfg["n"],
        "rows": totals,
        "changes": cfg["relative_change"],
        "rounds": cfg["rounds"],
    }


def trials(f):
    q = read(f / "questions.json")
    require(q == make()[0], "Wrong reasoning test")
    results = {}
    for tag, a, b in [
        ("qwen", "C7", "five"),
        ("dory", "1", "2"),
        ("modes", "direct", "deliberate"),
    ]:
        path = f / (tag + "-outputs.json")
        log = read(path)
        require(log["questions"] == digest(f / "questions.json"), "Prompt hash changed")
        result = grade_trials(log["rows"], [a, b])
        require(
            {**result, "lock": digest(path)} == read(f / (tag + "-result.json")),
            "Nonreproducible grades",
        )
        matrix = {(r["id"], r["setting"], r["rep"]): r for r in log["rows"]}
        result["truncated"] = sum(r["stop"] != "stop" for r in log["rows"])
        result["different_repeats"] = sum(
            matrix[row["id"], name, 0]["answer"] != matrix[row["id"], name, 1]["answer"]
            for name in [a, b]
            for row in q
        )
        if tag == "modes":
            result["separated"] = {
                k: sum(
                    bool(r.get("separate_reasoning"))
                    for r in log["rows"]
                    if r["setting"] == k
                )
                for k in (a, b)
            }
        for change in result["changed"]:
            u, v = (matrix[change["id"], key, change["rep"]] for key in (a, b))
            if tag == "qwen":
                i = next(
                    (j for j, (x, y) in enumerate(zip(u["ids"], v["ids"])) if x != y),
                    min(u["tokens"], v["tokens"]),
                )
                change["first_token"] = i + 1
                change["margins"] = [
                    z["margin"][i] if i < z["tokens"] else None for z in (u, v)
                ]
        results[tag] = result
    return results


def causes(folder):
    p = folder / "transform"
    table = read(p / "joint-causes.json")
    r = read(p / "joint-stock-reserve2.json")
    require(
        table["lock"] == digest(p / "joint-stock-reserve2.json"),
        "Attribution ledger mismatch",
    )
    v = table["votes"]
    require(
        v["0"] == r["actual"]["cautious"] and v["3"] == r["actual"]["joint"],
        "Attribution endpoint mismatch",
    )
    counts = {"gains": Counter(), "losses": Counter()}
    for a, b, c, d, y in zip(*(v[str(i)] for i in range(4)), r["truth"], strict=True):
        if (a == y) == (d == y):
            continue
        label = "gains" if d == y else "losses"
        index = int((b == y) == (d == y)) + 2 * int((c == y) == (d == y))
        counts[label][
            ["joint only", "input alone", "output alone", "either alone"][index]
        ] += 1
    return {k: dict(v) for k, v in counts.items()}


def audit(folder, include_trials=True):
    summary = summarize(folder)
    print("Earlier missed warnings", summary["search"]["diagnosis"])
    print("Initial fit", summary["guard"]["search"]["first"])
    print("Outside first repair", summary["novel"])
    j = joint(folder)
    print("Two-matrix interventions", causes(folder))
    print(
        "Joint guard", j["n"], "protected. Additional comparison", j["rows"]["reserve2"]
    )
    if include_trials:
        for k, v in trials(folder / "reasoning").items():
            print(k, v["stats"]["all"])


def run(folder, download, t5, flan):
    from transform_audit import run as replay

    require(
        not folder.is_relative_to(ROOT / "evidence"),
        "Keep the archived evidence separate",
    )
    replay(folder, download, t5, flan)
    args = []
    if t5:
        args += ["--t5", t5.resolve()]
    if flan:
        args += ["--flan", flan.resolve()]
    for stage, proof in (
        ("repair_capture", "features-future"),
        ("margin_repair", "guard-policy"),
        ("repair_verify", "guard-future"),
        ("expand_guards", "expanded-policy"),
        ("expanded_replay", "expanded-future"),
        ("repair_path", "paths-repaired"),
        ("challenge_alarm", "alarm-scores"),
        ("fresh_decisions", "novel-scored"),
        ("joint_capture", "joint-input-reserve2"),
        ("joint_fit", "joint-policy"),
        ("joint_replay", "joint-stock-reserve2"),
        ("joint_causes", "joint-causes"),
    ):
        if not (folder / f"transform/{proof}.json").is_file():
            call(stage + ".py", folder, *args)
    audit(folder, False)
