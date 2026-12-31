"""Audit the v203 recorded trial totals with the Python standard library only."""

from pathlib import Path
import json


def count(a, b, y):
    triples = list(zip(a, b, y, strict=True))
    return dict(
        n=len(y),
        before=sum(p == q for p, q in zip(a, y)),
        after=sum(p == q for p, q in zip(b, y)),
        won=sum(p != t == q for p, q, t in triples),
        lost=sum(p == t != q for p, q, t in triples),
    )


def main():
    d = json.loads(Path(__file__).with_name("retention.json").read_bytes())
    r = d["posthoc"]
    for key in ("base", "prior"):
        record = count(r[key], r["result"], r["goal"])
        if record != d["summary"][key]:
            raise ValueError("record mismatch")
        print("Replay against", key, record)
    flags = [
        i
        for i, (p, q, t) in enumerate(
            zip(r["base"], r["prior"], r["goal"], strict=True)
        )
        if p == t != q
    ]
    if flags != d["disputes"]:
        raise ValueError("disputed case mismatch")
    for label, q in d["first_pass"].items():
        print("Before follow-up", label, count(q["base"], q["candidate"], q["goal"]))
    for key, values in d["margins"].items():
        if len(values) != len(flags) or min(values.values()) < d["threshold"]:
            raise ValueError("weak answer at batch " + key)
    print("Restored positions", flags)
    print(
        "Smallest observed repaired margin",
        min(min(q.values()) for q in d["margins"].values()),
    )


if __name__ == "__main__":
    main()
