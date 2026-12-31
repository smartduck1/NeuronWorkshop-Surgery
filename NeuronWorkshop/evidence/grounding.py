"""Recount cross-modal trials from recorded decisions. Uses only Python's standard library."""

import json
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
    for tag, n in [("novel", 128), ("transfer", 288)]:
        row = data[tag]
        if any(len(v) != n for v in row.values()):
            raise ValueError("length mismatch")
        for key in ["forecast", "mismatch", "shuffle"]:
            print(
                tag, key, sum(a == b for a, b in zip(row[key], row["truth"])), "of", n
            )
    r = data["reverse"]
    if any(len(r[k]) != 128 for k in ["truth", "assignment", "projected"]):
        raise ValueError("missing board")

    def words(positions):
        return "".join("LR"[v % 2] + "TB"[v // 2] for v in positions)

    donor = words(r["assignment"])
    original = words(r["truth"])
    print(
        "Single image decoding",
        sum(a == b for a, b in zip(r["assignment"], r["projected"])),
        "of 128",
    )
    if any(
        list(zip(r["truth"], r["assignment"])).count((i, j)) != 8
        for i in range(4)
        for j in range(4)
    ):
        raise ValueError("unbalanced assignment")
    for k in ["ordinary", "visual", "mismatch"]:
        if len(r[k]) != 256:
            raise ValueError("missing answer")
        rows = list(zip(r[k], donor, original))
        print(
            k,
            "matches visual",
            sum(x == y for x, y, _ in rows),
            "of 256, conflict",
            sum(x == y != z for x, y, z in rows),
            "of 128, agrees with story",
            sum(x == z for x, _, z in rows),
        )


if __name__ == "__main__":
    main()
