"""Evaluate committed switch probabilities. All numbers are paired over exactly the same changed answers."""

from __future__ import annotations

import math
from statistics import mean


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def metrics(q, truth, policy):
    check(len(q) == len(truth) and len(q) > 0, "Empty or mismatched sample")
    check(
        all(
            len(p) == 3 and all(0 <= x <= 1 for x in p) and abs(sum(p) - 1) < 1e-7
            for p in q
        ),
        "Invalid probability vector",
    )
    n = len(q)
    y = list(truth)
    check(all(t in (0, 1, 2) for t in y), "Wrong grade")
    labels = [max(range(3), key=lambda j: p[j]) for p in q]
    calls = [
        (label if label != 0 and p[label] >= policy["minimum"] else 0)
        for p, label in zip(q, labels, strict=True)
    ]

    def counts(group):
        return [sum(bool(t == c) for t in group) for c in range(3)]

    def matrix(votes):
        return [counts([t for j, t in enumerate(y) if votes[j] == c]) for c in range(3)]

    def rank(c):
        order = sorted(range(n), key=lambda i: -q[i][c])
        found = 0
        ap = 0.0
        for pos, row in enumerate(order, 1):
            if y[row] == c:
                found += 1
                ap += found / pos
        return {
            "review": counts([y[i] for i in order[: math.ceil(n * policy["budget"])]]),
            "ap": ap / max(1, found),
        }

    predicted = sum(p[2] - p[1] for p in q)
    return {
        "seen": n,
        "forecast_net": predicted,
        "matrix": matrix(calls),
        "argmax": matrix(labels),
        "brier": mean(
            sum((p[k] - float(t == k)) ** 2 for k in range(3))
            for t, p in zip(y, q, strict=True)
        ),
        "loss": rank(1),
        "gain": rank(2),
    }


def grade(table, truth, policy):
    check(len(truth) == len(table["before"]), "Wrong count")
    base = sum(a == b for a, b in zip(table["before"], truth, strict=True))
    out = {}
    for name, item in table["edits"].items():
        ids = item["ix"]
        check(
            ids == sorted(set(ids)) and all(0 <= i < len(truth) for i in ids),
            "Duplicate or bad index",
        )
        left = [table["before"][i] for i in ids]
        right = item["new"]
        check(
            all(a != b for a, b in zip(left, right, strict=True)),
            "Unchanged prediction passed as a switch",
        )
        y = [
            1 if truth[i] == a else (2 if truth[i] == b else 0)
            for i, a, b in zip(ids, left, right, strict=True)
        ]
        net = y.count(2) - y.count(1)
        out[name] = {
            "loss": y.count(1),
            "gain": y.count(2),
            "other": y.count(0),
            "net": net,
            "right": base + net,
            "truth": y,
            "methods": {k: metrics(t, y, policy) for k, t in item["prob"].items()},
        }
    return {"n": len(truth), "base": base, "edits": out}


def joined(forecasts, scores, policy):
    main = policy["primary"]
    y = [t for report in scores for t in report["edits"][main]["truth"]]
    methods = {}
    for k in forecasts[0]["edits"][main]["prob"]:
        v = [p for table in forecasts for p in table["edits"][main]["prob"][k]]
        methods[k] = metrics(v, y, policy)
    choices = {}
    for key in forecasts[0]["edits"]:
        reports = [s["edits"][key] for s in scores]
        choices[key] = {
            c: sum(e[c] for e in reports)
            for c in ("net", "gain", "loss", "other", "right")
        }
        choices[key]["expected"] = sum(
            e["methods"][policy["predictor"]]["forecast_net"] for e in reports
        )
    return {
        "n": sum(s["n"] for s in scores),
        "base": sum(s["base"] for s in scores),
        "methods": methods,
        "plans": choices,
    }
