"""Choose a minimum set of recordings distinguishing known model behaviors, allowing corrupted observations."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from wsp_history import History, canonical, grade, sha, write


def load(sources, suite):
    cases = None
    answers = {}
    hashes = {}
    for spec in sources:
        prefix, path = spec.split("=", 1)
        h = History(Path(path))
        current = h.cases(suite)
        if cases is None:
            cases = current
        if current != cases:
            raise ValueError("Different grading cases or recording hashes")
        for key in h.names():
            a = h.answers(suite, key, True)
            digest = h.node(key)["weight_sha"]
            if digest in hashes.values():
                other = next(k for k, v in hashes.items() if v == digest)
                if answers[other] != a:
                    raise ValueError("Same model gave different answers")
                continue
            label = prefix + "/" + key
            if label in answers:
                raise ValueError("Duplicate node alias")
            answers[label] = a
            hashes[label] = digest
    return cases, answers, hashes


def design(cases, answers, errors=1):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    if type(errors) is not int or not 0 <= errors <= 8 or not 2 <= len(answers) <= 50:
        raise ValueError("Invalid size")
    if not cases or any(set(a) != set(cases) for a in answers.values()):
        raise ValueError("Unmatched predictions")
    if any(c.get("metric", "accuracy") != "accuracy" for c in cases.values()):
        raise ValueError("Expected classification cases")
    models = sorted(answers)
    pairs = list(combinations(range(len(models)), 2))
    d = 2 * errors + 1
    by_group = defaultdict(dict)
    patterns = {}
    for k, c in sorted(cases.items()):
        g = c.get("group")
        if not isinstance(g, str) or not g.strip():
            raise ValueError("Recording group required")
        bits = tuple(int(grade(c, answers[m][k])) for m in models)
        if min(bits) == max(bits):
            continue
        diff = tuple(i for i, (left, right) in enumerate(pairs) if bits[left] != bits[right])
        if diff not in by_group[g]:
            by_group[g][diff] = k
            patterns[k] = bits
    rows = []
    cols = []
    ids = []
    group_ids = []
    offset = len(pairs)
    for group, items in sorted(by_group.items()):
        for diffs, k in items.items():
            rows.extend(diffs)
            cols.extend([len(ids)] * len(diffs))
            if len(items) > 1:
                rows.append(offset)
                cols.append(len(ids))
            ids.append(k)
            group_ids.append(group)
        offset += int(len(items) > 1)
    if not ids:
        raise ValueError("These checkpoints are indistinguishable by correctness")
    a = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(offset, len(ids)))
    lower = np.r_[np.full(len(pairs), d), np.zeros(offset - len(pairs))]
    upper = np.r_[np.full(len(pairs), np.inf), np.ones(offset - len(pairs))]
    result = milp(
        np.ones(len(ids)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(a, lower, upper),
        options={"time_limit": 60.0, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        raise ValueError(
            "No feasible code found. Reduce the error budget or add independent recordings."
        )
    selected = np.flatnonzero(result.x > 0.5)
    chosen = [ids[i] for i in selected]
    groups = [group_ids[i] for i in selected]
    if len(groups) != len(set(groups)):
        raise ArithmeticError("Correlated selections")
    codes = {m: "".join(str(patterns[q][i]) for q in chosen) for i, m in enumerate(models)}
    distances = {a + " | " + b: distance(codes[a], codes[b]) for a, b in combinations(models, 2)}
    if min(distances.values()) < d:
        raise ArithmeticError("Invalid certificate")
    return dict(
        models=models,
        errors=errors,
        groups=groups,
        ids=chosen,
        cases={k: cases[k] for k in chosen},
        codes=codes,
        minimum_distance=min(distances.values()),
        distances=distances,
        optimal=bool(result.success),
        lower_bound=float(result.mip_dual_bound),
        population=len(cases),
        suite_hash=sha(canonical(cases)),
    )


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def diagnose(data, bits):
    codes = data["codes"]
    n = len(data["ids"])
    if len(bits) != n or set(bits) - set("01?"):
        raise ValueError("Use 1 correct, 0 wrong or ? unavailable")
    if len(codes) < 2 or any(len(v) != n or set(v) - set("01") for v in codes.values()):
        raise ValueError("Bad reference code")
    d = min(distance(a, b) for a, b in combinations(codes.values(), 2))
    if d != data["minimum_distance"] or d <= 2 * data["errors"]:
        raise ValueError("Bad separation certificate")
    scores = {
        m: sum(a != b and b != "?" for a, b in zip(code, bits, strict=True))
        for m, code in codes.items()
    }
    best = min(scores.values())
    choices = sorted(k for k, v in scores.items() if v == best)
    ok = len(choices) == 1 and best <= data["errors"] and 2 * best + bits.count("?") < d
    return dict(
        match=choices[0] if ok else None,
        status="consistent" if ok else "inconclusive",
        closest=choices,
        errors=best,
        missing=bits.count("?"),
        distances=scores,
    )


def check(data):
    count = 0
    for model, code in data["codes"].items():

        def trial(bits):
            if diagnose(data, bits)["match"] != model:
                raise ValueError("Incorrect identification")

        trial(code)
        if data["errors"] >= 1:
            for i in range(len(code)):
                for symbol in ("?", str(1 - int(code[i]))):
                    trial(code[:i] + symbol + code[i + 1 :])
                    count += 1
    return count


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="op", required=True)
    p = sub.add_parser("fit")
    p.add_argument("suite")
    p.add_argument("dest", type=Path)
    p.add_argument("vaults", nargs="+")
    p.add_argument("--errors", type=int, default=1)
    p = sub.add_parser("match")
    p.add_argument("report", type=Path)
    p.add_argument("bits")
    p = sub.add_parser("score")
    p.add_argument("report", type=Path)
    p.add_argument("answers", type=Path)
    args = cli.parse_args()
    if args.op == "fit":
        cases, answers, models = load(args.vaults, args.suite)
        print("Unique models", len(models), "cases", len(cases), flush=True)
        result = design(cases, answers, args.errors)
        result.update(suite=args.suite, hashes=models)
        result["corruption_trials"] = check(result)
        write(args.dest, result)
        print(
            len(result["ids"]),
            "cases",
            result["minimum_distance"],
            "distance",
            "optimal",
            result["optimal"],
            "trials",
            result["corruption_trials"],
        )
    else:
        data = json.loads(args.report.read_bytes())
        if args.op == "score":
            answers = json.loads(args.answers.read_bytes())
            if set(answers) - set(data["ids"]):
                raise ValueError("Unknown case")
            bits = "".join(
                "?" if k not in answers else str(int(grade(data["cases"][k], answers[k])))
                for k in data["ids"]
            )
        else:
            bits = args.bits
        print(json.dumps(diagnose(data, bits), indent=2))


if __name__ == "__main__":
    main()
