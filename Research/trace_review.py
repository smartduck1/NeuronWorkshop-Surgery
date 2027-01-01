"""Learn a review order from past edit outcomes, then compare at equal review budgets without changing any answers."""

import argparse
import json
import math
from pathlib import Path

from pair_audit import BOTH, FIX, predict
from research import ROOT, read, require


def odds(p):
    v = min(max(p, 1e-5), 1 - 1e-5)
    return math.log(v / (1 - v)) / 4


def features(prior, scan, belief):
    """Use precomputed predictions alone. No answer keys or case identities in the feature vector."""
    order = predict(prior, scan, belief, 0.5)["rank"]
    require(
        len(scan["linear"]) == len(prior)
        and all(0 <= y < len(b) for y, b in zip(scan["linear"], belief, strict=True)),
        "Linear votes differ",
    )
    out = {}
    for i in order:
        a, b = prior[i], scan["both"][i]
        v = belief[i]
        l, r, z = (scan[k][i] for k in ("left", "right", "linear"))
        out[i] = [
            1.0,
            v[a],
            v[b],
            odds(v[a]),
            odds(v[b]),
            (int(l == a) + int(r == a)) / 2,
            (int(l == b) + int(r == b)) / 2,
            int(l == r == a),
            int(l == r == b),
            int(z == a),
            int(z == b),
        ]
    return out


def infer(x, w):
    z = sum(a * b for a, b in zip(x, w, strict=True))
    return 1 / (1 + math.exp(-max(-40, min(40, z))))


def fit(history):
    """Fit logistic weights with fixed L2 regularization on earlier changes only."""
    examples = []
    for prior, scan, belief, key in history:
        require(
            len(key) == len(prior)
            and all(0 <= y < len(b) for y, b in zip(key, belief, strict=True)),
            "Bad labels",
        )
        for i, x in features(prior, scan, belief).items():
            examples.append((x, int(prior[i] == key[i])))
    require({t for _, t in examples} == {0, 1}, "Need losses and nonlosses")
    w = [0.0] * len(examples[0][0])
    for _ in range(180):
        grad = [0.0] * len(w)
        for row, t in examples:
            e = infer(row, w) - t
            for col, v in enumerate(row):
                grad[col] += e * v
        w = [
            v - grad[i] / len(examples) - (0.005 * v if i else 0.0)
            for i, v in enumerate(w)
        ]
    return w


def queue(prior, scan, belief, w):
    """Return both ordered queues over changed rows, before viewing the evaluation key."""
    require(
        len(w) == 11 and all(math.isfinite(v) for v in w), "Invalid parameter vector"
    )
    rows = features(prior, scan, belief)
    risk = {i: infer(v, w) for i, v in rows.items()}
    original = sorted(rows, key=lambda i: (-belief[i][prior[i]], i))
    learned = sorted(rows, key=lambda i: (-risk[i], i))
    return {"original": original, "learned": learned, "score": risk}


def score(prior, candidate, truth, order, budget):
    require(
        len(prior) == len(candidate) == len(truth) and 0 <= budget <= len(order),
        "Mismatched review budget",
    )
    require(
        set(order)
        == {i for i, (a, b) in enumerate(zip(prior, candidate, strict=True)) if a != b}
        and len(order) == len(set(order)),
        "Missing or duplicate changes",
    )
    touched = set(order[:budget])
    losses = {i for i in order if prior[i] == truth[i]}
    wins = {i for i in order if candidate[i] == truth[i]}
    return {
        "reviewed": budget,
        "caught": len(touched & losses),
        "missed": len(losses - touched),
        "false": len(touched - losses),
        "wins_flagged": len(touched & wins),
        "other_flagged": len(touched - wins - losses),
        "at_all_depths": sum(
            (len(order) - j) for j, i in enumerate(order) if i in losses
        ),
    }


def history_inputs(p):
    history = []
    for k in ("pblind", "publisher"):
        r = read(p / f"pair-preview-{k}.json")
        base = r["scans"][BOTH]["both"]
        scan = r["scans"][FIX]
        require(
            base == read(p / f"pair-base-joint-{k}.json")["votes"]
            and scan["both"] == read(p / f"pair-stock-{k}.json")["votes"],
            "Check forecast versus stock",
        )
        y = read(p / f"pair-grade-{k}.json")["truth"]
        history.append((base, scan, r["belief"], y))
    return history


def study(folder):
    p = folder / "transform"
    history = history_inputs(p)
    w = fit(history)
    trials = read(p / "cycle-lock.json")
    panels = trials["views"]
    ranks = {
        k: queue(row["prior"], row["scan"], row["prob"], w) for k, row in panels.items()
    }
    result = {}
    for k, order in ranks.items():
        row = panels[k]
        before = row["prior"]
        after = row["scan"]["both"]
        n = len(predict(before, row["scan"], row["prob"], trials["threshold"])["warn"])
        truth = read(p / f"cycle-grade-{k}.json")["truth"]
        require(
            after == read(p / f"cycle-after-{k}.json")["votes"]
            and before == read(p / f"cycle-before-{k}.json")["votes"],
            "Deployment mismatch",
        )
        methods = ("original", "learned")
        stats = {tag: score(before, after, truth, order[tag], n) for tag in methods}
        acquired = set(order["learned"][:n]) - set(order["original"][:n])
        dropped = set(order["original"][:n]) - set(order["learned"][:n])

        def losses(ids, key=truth, base=before):
            return sorted(i for i in ids if key[i] == base[i])

        result[k] = {
            **stats,
            "caught_new": losses(acquired),
            "missed_new": losses(dropped),
            "curve": {
                tag: [
                    1 if truth[i] == before[i] else -1 if truth[i] == after[i] else 0
                    for i in order[tag]
                ]
                for tag in methods
            },
            "order": {tag: order[tag] for tag in methods},
        }
    return {"weights": w, "panels": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "evidence")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include both queues and verdicts for each rank",
    )
    parser.add_argument(
        "--input", type=Path, help="Unlabeled JSON with prior, scan and prob fields"
    )
    args = parser.parse_args()
    if args.input:
        view = read(args.input)
        report = queue(
            view["prior"],
            view["scan"],
            view["prob"],
            fit(history_inputs(args.folder / "transform")),
        )
    else:
        report = study(args.folder)
        if not args.full:
            for panel in report["panels"].values():
                del panel["curve"], panel["order"]
    print(json.dumps(report, indent=2, allow_nan=False))
