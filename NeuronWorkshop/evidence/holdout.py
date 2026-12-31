"""Validate disjoint operation membership and count correct positions on the isolated writer."""

import json
from pathlib import Path
from itertools import product


def main():
    data = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
    for name, t in data.items():
        got = set()
        if {tuple(k["held"]) for k in t["folds"]} != set(product(range(2), repeat=3)):
            raise ValueError("incomplete operation grid")
        for fold in t["folds"]:
            ids = fold["tested"]
            if len(ids) != 12 or fold["trained"] != 1008 or got.intersection(ids):
                raise ValueError("invalid membership")
            x, y, d = fold["held"]
            truth = (1 - y) + 2 * x if d else y + 2 * (1 - x)
            if any(t["target"][i] != truth for i in ids):
                raise ValueError("wrong motion target")
            if sum(t["excluded"][i] == truth for i in ids) != fold["correct"]:
                raise ValueError("score drift")
            got.update(ids)
        if got != set(range(96)):
            raise ValueError("incomplete probe coverage")
        print(
            name,
            "all combinations vs one held out",
            *[
                sum(a == b for a, b in zip(t[k], t["target"]))
                for k in ("reference", "excluded")
            ],
        )


if __name__ == "__main__":
    main()
