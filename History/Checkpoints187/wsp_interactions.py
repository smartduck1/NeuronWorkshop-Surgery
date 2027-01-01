"""Separate merge gains from losses, using both parent replays on the same answers."""

import argparse
from pathlib import Path

from wsp_history import History, grade, write


def interaction(history, suite, root, left, right, merged):
    if set(history.node(merged)["parents"]) != {left, right} or left == right:
        raise ValueError("Expected the two direct parents")
    if not all(root in history.ancestors(n) for n in [left, right]):
        raise ValueError("Need a shared baseline")
    spec = history.cases(suite)
    predictions = [history.answers(suite, n) for n in [root, left, right, merged]]
    patterns = {format(i, "04b"): [] for i in range(16)}
    for k, row in spec.items():
        bits = "".join(str(int(grade(row, p[k]))) for p in predictions)
        patterns[bits].append(k)
    return dict(
        order=[root, left, right, merged],
        suite=suite,
        patterns=patterns,
        counts={k: len(v) for k, v in patterns.items()},
        only_merge_fixes=patterns["0001"],
        only_merge_breaks=patterns["1110"],
        rescued_by_merge=patterns["1001"],
        both_parent_gains_lost=patterns["0110"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vault", type=Path)
    for arg in ("suite", "root", "left", "right", "merged"):
        p.add_argument(arg)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = interaction(History(a.vault), a.suite, a.root, a.left, a.right, a.merged)
    write(a.output, report)
    print("Case counts by correctness pattern", report["order"], report["counts"])
