"""Attribute wins and regressions by source recording and checkpoint across one or more branches."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from wsp_history import History, error_cost, grade, write


def sign_p(wins, losses):
    # Two-sided conditional sign test, counting non-tied recordings once.
    n = wins + losses
    if not n:
        return 1.0
    m = min(wins, losses)
    if 2 * m >= n - 1:
        return 1.0
    z = term = 1
    for i in range(1, m + 1):
        term = term * (n + 1 - i) // i
        z += term
    return min(1.0, z / (1 << (n - 1)))


def slices(cases, a, b):
    if not cases or set(a) != set(b) or set(cases) != set(a):
        raise ValueError("Need complete matched cases")
    # One group can have multiple crops. Don't silently count each as an independent experiment.
    groups = defaultdict(list)
    changed = Counter()
    for k, c in cases.items():
        g = c.get("group") or c.get("stimulus") or k
        if not isinstance(g, str):
            raise ValueError("Invalid group")
        delta = error_cost(c, a[k]) - error_cost(c, b[k])
        groups[g].append((k, delta))
        if a[k] != b[k] and grade(c, a[k]) and grade(c, b[k]):
            changed["valid_rewrites"] += 1
        if delta > 0:
            changed["better"] += 1
        if delta < 0:
            changed["worse"] += 1
    won = lost = mixed = 0
    net = 0
    for v in groups.values():
        tot = sum(i for _, i in v)
        net += tot
        won += tot > 0
        lost += tot < 0
        mixed += min(i for _, i in v) < 0 < max(i for _, i in v)
    return dict(
        cases=len(cases),
        groups=len(groups),
        better=changed["better"],
        worse=changed["worse"],
        valid_rewrites=changed["valid_rewrites"],
        net_errors_saved=net,
        won_groups=won,
        lost_groups=lost,
        mixed_groups=mixed,
        sign_p=sign_p(won, lost),
    )


def adjust(rows):
    # Holm correction across *all* tested slices and candidates in this call.
    order = sorted(rows, key=lambda x: x["sign_p"])
    worst = 0
    for i, r in enumerate(order):
        worst = max(worst, (len(order) - i) * r["sign_p"])
        r["adjusted_p"] = min(1.0, worst)
        r["direction"] = (
            "improves"
            if r["won_groups"] > r["lost_groups"]
            else "regresses"
            if r["won_groups"] < r["lost_groups"]
            else "tied"
        )
        r["signal"] = r["adjusted_p"] < 0.05


def report(h, suite, base, nodes):
    if base in nodes or len(set(nodes)) != len(nodes) or not nodes:
        raise ValueError("Choose distinct candidates")
    cases = h.cases(suite)
    metrics = {v.get("metric") == "wer" for v in cases.values()}
    if len(metrics) != 1:
        raise ValueError("Separate word errors and classification cases")
    cohorts = defaultdict(dict)
    for k, c in cases.items():
        cohorts["all"][k] = c
        for name in ("source", "view", "language"):
            if name in c:
                cohorts[name + "=" + str(c[name])][k] = c
        if (
            c.get("metric") != "wer"
            and c.get("exact")
            and len(c.get("accept", [])) == 1
            and len(c["accept"][0]) <= 8
        ):
            cohorts["label=" + c["accept"][0]][k] = c
    a = h.answers(suite, base, deep=True)
    rows = []
    by_case = defaultdict(dict)
    hashes = {base: h.node(base)["weight_sha"]}
    for node in nodes:
        b = h.answers(suite, node, deep=True)
        hashes[node] = h.node(node)["weight_sha"]
        for name, subset in cohorts.items():
            rows.append(
                dict(
                    node=node,
                    slice=name,
                    **slices(subset, {k: a[k] for k in subset}, {k: b[k] for k in subset}),
                )
            )
        for k, c in cases.items():
            if a[k] != b[k]:
                by_case[k][node] = error_cost(c, a[k]) - error_cost(c, b[k])
    adjust(rows)
    return dict(
        suite=suite,
        baseline=base,
        weights=hashes,
        stats=rows,
        changed=by_case,
        avoidable_losses=[
            k
            for k, d in by_case.items()
            if min(d.values()) < 0 and (len(d) < len(nodes) or max(d.values()) >= 0)
        ],
        common_losses=[k for k, d in by_case.items() if len(d) == len(nodes) and max(d.values()) < 0],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vault", type=Path)
    cli.add_argument("suite")
    cli.add_argument("base")
    cli.add_argument("dest", type=Path)
    cli.add_argument("nodes", nargs="+")
    a = cli.parse_args()
    audit = report(History(a.vault), a.suite, a.base, a.nodes)
    write(a.dest, audit)
    for r in audit["stats"]:
        if r["slice"] == "all" or r["signal"]:
            print(
                r["node"],
                r["slice"],
                "views improved",
                r["better"],
                "worse",
                r["worse"],
                "group wins/losses",
                r["won_groups"],
                r["lost_groups"],
                "Holm p",
                round(r["adjusted_p"], 6),
            )
