"""Recompute paired results from recorded predictions. No model or third-party packages needed."""

import json
from pathlib import Path


def tally(q):
    points = list(zip(q["before"], q["after"], q["goal"], strict=True))
    assert len(points) == 600
    old = [a == y for a, b, y in points]
    new = [b == y for a, b, y in points]
    won = [j for j, (a, b) in enumerate(zip(old, new)) if b and not a]
    lost = [j for j, (a, b) in enumerate(zip(old, new)) if a and not b]
    pairs = sum(a and b for a, b in zip(new[::2], new[1::2]))
    return dict(
        parent=sum(old), hits=sum(new), wins=len(won), losses=len(lost), pairs=pairs
    )


def main():
    d = json.loads(Path(__file__).with_name("wiring.json").read_bytes())
    for name, points in d["decisions"].items():
        summary = tally(points)
        assert all(v == d["summary"][name][k] for k, v in summary.items()), name
        print(name, summary)
    r = d["retrospective"]
    score = d["summary"]["reserve"]["parent"]
    changes = set()
    for row in r["timeline"]:
        score += len(row["won"]) - len(row["lost"])
        assert row["correct"] == score
        changes.update(row["lost"])
    assert score == d["summary"]["reserve"]["hits"]
    assert changes == set(r["first_loss"])
    print("First observed reserve losses", r["first_loss"])
    print("Recorded totals and reserve timeline agree.")


if __name__ == "__main__":
    main()
