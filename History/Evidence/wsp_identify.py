"""Diagnose known checkpoint behavior from graded answers using a minimum-depth decision tree."""

import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

from wsp_deck import write
from wsp_equivalence import equivalent
from wsp_verdict import read, require


def optimum(keys, signatures):
    """Exact minimax depth over observed, noiseless signatures. Ties minimize total path length."""
    names = tuple(sorted(signatures))
    require(
        len(keys) == len(set(keys)) and 0 < len(keys) <= 22 and 0 < len(names) <= 18,
        "bad fingerprint dimensions",
    )
    require(
        all(
            len(row) == len(keys) and all(type(v) is int and v in (0, 1) for v in row)
            for row in signatures.values()
        ),
        "binary grades required",
    )

    @lru_cache(None)
    def solve(ids):
        best = None
        for j, key in enumerate(keys):
            miss = tuple(i for i in ids if not signatures[i][j])
            hit = tuple(i for i in ids if signatures[i][j])
            if not miss or not hit:
                continue
            a, b = solve(miss), solve(hit)
            rank = (1 + max(a["depth"], b["depth"]), len(ids) + a["total"] + b["total"], key)
            if best is None or rank < best[0]:
                best = (rank, dict(depth=rank[0], total=rank[1], ask=key, correct=b, incorrect=a))
        if best is None:
            return dict(depth=0, total=0, matches=list(ids))
        return best[1]

    answer = solve(names)
    return answer


def locate(keys, signatures, observed, errors=0):
    require(type(errors) is int and 0 <= errors <= len(keys), "invalid error allowance")
    require(
        set(observed) <= set(keys)
        and all(type(v) is int and v in (0, 1) for v in observed.values()),
        "invalid observation",
    )
    distances = {
        k: [q for q, v in zip(keys, row, strict=True) if q in observed and observed[q] != v]
        for k, row in signatures.items()
    }
    active = sorted(k for k, v in distances.items() if len(v) <= errors)
    # An unanswered bit may still be wrong if a candidate has remaining error budget.
    splits = []
    for j, q in enumerate(keys):
        if q in observed:
            continue
        sizes = [
            sum(len(distances[k]) + (signatures[k][j] != y) <= errors for k in active)
            for y in (0, 1)
        ]
        if active and len({signatures[k][j] for k in active}) > 1:
            counts = [sum(signatures[k][j] == y for k in active) for y in (0, 1)]
            splits.append((max(sizes), max(counts), q))
    next_q = None
    if len(active) > 1 and splits:
        if errors:
            next_q = min(splits)[-1]
        else:
            next_q = optimum(keys, {k: signatures[k] for k in active}).get("ask")
    return dict(
        status="unknown" if not active else "ambiguous" if len(active) > 1 else "compatible",
        compatible=active,
        next=next_q,
        mismatches=distances,
        observed=observed,
        error_budget=errors,
    )


def design(cube, win):
    require(cube["control_clean"] and win["controls_ok"], "control mismatch")
    keys = [c["id"] for c in cube["cases"]]
    require(keys == [c["id"] for c in win["cases"]], "unmatched panel order")
    signatures = {
        platform + "-" + str(n): [r["values"][n] for r in data["cases"]]
        for platform, data, corners in [
            ("linux", cube, range(8)),
            ("windows", win, win["present"]),
        ]
        for n in corners
    }
    tree = optimum(keys, signatures)
    tests = []
    for name, vals in signatures.items():
        answers = dict(zip(keys, vals, strict=True))
        node = tree
        route = []
        while "ask" in node:
            key = node["ask"]
            route.append(key)
            node = node["correct" if answers[key] else "incorrect"]
        require(name in node["matches"], "unreachable signature")
        tests.append(dict(profile=name, questions=route, matches=node["matches"]))
    dist = [
        (sum(i != j for i, j in zip(signatures[a], signatures[b])), a, b)
        for a, b in itertools.combinations(signatures, 2)
    ]
    min_d = min(t[0] for t in dist)
    return dict(
        keys=keys,
        signatures=signatures,
        tree=tree,
        paths=tests,
        min_distance=min_d,
        closest=[[a, b] for d, a, b in dist if d == min_d],
        note="These are answer patterns, not checkpoint identities. One new behavior may resemble an old profile. Never replace a hash check. There is no measured Windows signature for mask 1.",
    )


def grades(panel, rows):
    byid = {c["id"]: c for c in panel}
    out = {}
    for r in rows:
        key = r["id"]
        require(
            key in byid and key not in out and type(r["answer"]) is str,
            "unknown or duplicate diagnostic",
        )
        end = r["done"].split()
        require(
            len(end) >= 6 and end[0] == "DONE" and end[5] in ("stop", "length"),
            "invalid end marker",
        )
        out[key] = int(equivalent(byid[key], r["answer"], end[5])[0])
    return out


def confirm(root, model):
    controls = []
    for name, loc in [("windows", root / "windows"), ("linux", root)]:
        for k, m in [("null", 0), ("full", 7)]:
            f = loc / "ablation" / ("q3m" + k) / "raw.jsonl"
            inputs = grades(
                read(root / "panel.json"), map(json.loads, f.read_bytes().splitlines())
            )
            result = locate(model["keys"], model["signatures"], inputs)
            require(name + "-" + str(m) in result["compatible"], "control fingerprint drift")
            controls.append(dict(control=name + "-" + k, compatible=result["compatible"]))
    return controls


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--answers", type=Path, help="raw.jsonl subset of the diagnostic panel")
    p.add_argument("--errors", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    from wsp_bounds import audit
    from wsp_cube import replay

    root = args.root
    local = root / "windows"
    panel = root / "panel.json"
    recipes = root / "cube_recipes"
    model = design(
        replay(root / "deck", panel, recipes, root / "ablation"),
        audit(local / "deck", panel, recipes, local / "ablation"),
    )
    model["controls"] = confirm(root, model)
    observed = (
        grades(read(panel), map(json.loads, args.answers.read_bytes().splitlines()))
        if args.answers
        else {}
    )
    result = locate(model["keys"], model["signatures"], observed, args.errors)
    if result["next"]:
        result["question"] = next(c["prompt"] for c in read(panel) if c["id"] == result["next"])
    if args.out:
        write(args.out, result)
    print(
        json.dumps(
            {k: result.get(k) for k in ("status", "compatible", "next", "question")},
            ensure_ascii=False,
        )
    )
