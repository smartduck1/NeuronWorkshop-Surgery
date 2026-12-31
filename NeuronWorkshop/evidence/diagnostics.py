"""Recount the timing intervention. State and answer totals here count individual questions."""

import json
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_suffix(".json").read_text("utf-8"))
    for key, t in data["isolation"].items():
        print(
            key,
            "Max difference from ordinary writes with blank suffix",
            max(t["blank_" + k]["original"]["max_abs"] for k in ["mid", "last"]),
        )
        print(
            "Position changes after truncating at prefix",
            *[t["prefix_" + k]["original"]["changed"] for k in ["mid", "last"]],
        )
    for key, t in data["timing"].items():
        before = t["original"]
        after = t["timing"]
        if any(
            len(v) != len(before) or set(v) - {"+", "."}
            for k, v in t.items()
            if k != "medians"
        ):
            raise ValueError("malformed decisions")
        print(
            key,
            "questions",
            len(before),
            "before, retimed, first turn cut",
            *[t[k].count("+") for k in ["original", "timing", "cut"]],
        )
        print(
            "won",
            sum(a == "." and b == "+" for a, b in zip(before, after)),
            "lost",
            sum(a == "+" and b == "." for a, b in zip(before, after)),
        )
        print(
            "active before and after",
            t["original_active"].count("+"),
            t["timing_active"].count("+"),
            "retimed position correct",
            t["timing_state"].count("+"),
        )


if __name__ == "__main__":
    main()
