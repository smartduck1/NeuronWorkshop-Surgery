"""Retrospective token interaction bounds for four greedy runs, including censored top-two probabilities."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cross_predict import index, read


def gap(row, anchor, rival):
    """Interval for log p(anchor) - log p(rival). None is an unbounded endpoint."""
    if anchor == rival:
        raise ValueError("Two distinct choices required")
    scores = dict(zip(row[1:3], row[3:5]))
    if anchor in scores and rival in scores:
        g = scores[anchor] - scores[rival]
        return [g, g]
    if anchor in scores:
        return [scores[anchor] - row[4], None]
    if rival in scores:
        return [None, row[4] - scores[rival]]
    return [None, None]


def linear(terms):
    """Conservative signed sum of log-odds intervals."""
    limits = [0.0, 0.0]
    for sign, (lo, hi) in terms:
        if sign not in (-1, 1):
            raise ValueError("Expected signed summands")
        for i, v in enumerate((lo, hi) if sign == 1 else (hi, lo)):
            if limits[i] is None or v is None:
                limits[i] = None
            else:
                limits[i] += sign * v
    return limits


def analyze(observations):
    """First combined fork only. Do not attribute events downstream of an unmatched history."""
    if len(observations) != 4:
        raise ValueError("Need original, A, B, combined")
    paths = [r["scores"] for r in observations]
    old, a, b, new = [[s[0] for s in path] for path in paths]
    k = next(
        (i for i, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new))
    )
    if k == min(len(old), len(new)):
        return {"kind": "same" if old == new else "end"}
    loc = {"position": k + 1, "prior": old[k], "rival": new[k]}
    if any(len(seq) <= k or seq[:k] != old[:k] for seq in (a, b)):
        return {**loc, "kind": "unmatched"}
    both_held = a[k] == b[k] == old[k]
    base, left, right, joined = [gap(s[k], old[k], new[k]) for s in paths]
    projected = linear([(1, left), (1, right), (-1, base)])
    residual = linear([(1, joined), (-1, projected)])
    if (
        projected[0] is not None
        and projected[0] > 1e-5
        and joined[1] is not None
        and joined[1] < -1e-5
    ):
        constraint = "opposite"
    elif projected[1] is not None and projected[1] < -1e-5:
        constraint = "compatible"
    else:
        constraint = "uncertain"
    return {
        **loc,
        "kind": "combined only" if both_held else "single changed",
        "single_tokens": [a[k], b[k]],
        "intervals": [base, left, right, joined],
        "additive": projected,
        "residual": residual,
        "constraint": constraint,
    }


def compare(obs):
    """Compare two repetitions, requiring a matching prefix and contenders across repetitions."""
    reports = [analyze(r) for r in obs]
    if len(reports) != 2:
        raise ValueError("Need two passes")
    x, y = reports
    comparable = "constraint" in x and "constraint" in y
    matched = False
    if comparable:
        k = x["position"]
        fields = ("position", "prior", "rival", "single_tokens")
        matched = all(x[t] == y[t] for t in fields) and all(
            a[0] == b[0]
            for a, b in zip(obs[0][0]["scores"][:k], obs[1][0]["scores"][:k])
        )
    return {
        "passes": reports,
        "matched": matched,
        "repeat_joint_only": matched and x["kind"] == "combined only",
        "repeat_opposite": matched and x["constraint"] == y["constraint"] == "opposite",
    }


def analyze_folder(path):
    cols = [index(read(path / f"run-{j}.json")) for j in range(4)]
    keys = sorted({x["id"] for x in cols[0].values()})
    if not keys or any(
        set(c) != {f"{k}/{i}" for k in keys for i in range(2)} for c in cols
    ):
        raise ValueError(
            "Need exactly two passes with the same IDs for all four settings"
        )
    cases = {}
    for k in keys:
        observations = [[c[f"{k}/{i}"] for c in cols] for i in range(2)]
        req = {r.get("request") for group in observations for r in group}
        if len(req) > 1:
            raise ValueError("Request mismatch")
        cases[k] = compare(observations)
    summary = {
        "n": len(cases),
        "by_pass": [
            dict(Counter(r["passes"][p]["kind"] for r in cases.values()))
            for p in range(2)
        ],
        **{
            t: [k for k, v in cases.items() if v[t]]
            for t in ("matched", "repeat_joint_only", "repeat_opposite")
        },
    }
    return {"summary": summary, "cases": cases}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--question")
    a = p.parse_args()
    out = analyze_folder(a.folder)
    print(
        json.dumps(
            out["cases"][a.question] if a.question else out["summary"],
            indent=2,
            allow_nan=False,
        )
    )
