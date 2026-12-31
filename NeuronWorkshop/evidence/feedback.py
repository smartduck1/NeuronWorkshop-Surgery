"""Recount the three recorded photo comparisons and all interventions. No model or assets needed."""

import json
from pathlib import Path
import random


def counts(a, b):
    if len(a) != len(b) or set(a + b) - {"0", "1"}:
        raise ValueError("unaligned decision bits")
    return [
        b.count("1"),
        sum(i == "0" and j == "1" for i, j in zip(a, b)),
        sum(i == "1" and j == "0" for i, j in zip(a, b)),
    ]


def interval(a, b, n=2000):
    # Resample entire image pairs together across all three related tasks.
    if len(a) != len(b) or len(a) != 1800:
        raise ValueError("expected three paired tasks")
    delta = [int(j) - int(i) for i, j in zip(a, b)]
    sums = [
        sum(delta[start + i] + delta[start + i + 1] for start in (0, 600, 1200))
        for i in range(0, 600, 2)
    ]
    rng = random.Random(204)
    runs = sorted(sum(rng.choices(sums, k=len(sums))) / 18 for _ in range(n))
    return [round(runs[k], 2) for k in (int(n * 0.025), int(n * 0.975))]


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("feedback.json").read_text())
    for name, d in data.items():
        print(name, "correct, gains, losses against starting model")
        rows = {k: "".join(v) for k, v in d["decisions"].items()}
        a = rows["parent"]
        for k, v in rows.items():
            if len(v) != 2400:
                raise ValueError("expected four panels")
            print(
                k, [counts(a[i : i + 600], v[i : i + 600]) for i in range(0, 2400, 600)]
            )
            if k != "parent":
                print(
                    "  added tasks, gain in percentage points, photo-pair bootstrap",
                    interval(a[600:], v[600:]),
                )
        print("interventions against", d["tested"])
        for k, v in d["cuts"].items():
            print(k, counts(rows[d["tested"]], "".join(v)))
        if rows[d["tested"]] != "".join(d["cuts"]["observe"]):
            raise ValueError("observation mismatch")
        print("Historical replay", counts("".join(d["prior"]), "".join(d["current"])))
    tail = json.loads(Path(__file__).with_name("final_trial.json").read_text())
    prev = "".join(data["bridge"]["current"])
    last = "".join(tail["replay"])
    assert (
        len(last) == len(prev) == 5928
        and counts(prev, last)[2] == tail["previous_successes_lost"]
    )
    parent = "".join(data["bridge"]["decisions"]["parent"])
    third = "".join(tail["third"])
    assert len(third) == len(parent) == 2400
    print("Last historical replay", counts("".join(tail["baseline"]), last))
    print(
        "Last exploratory photo replay",
        [counts(parent[i : i + 600], third[i : i + 600]) for i in range(0, 2400, 600)],
    )
    print(
        "Language",
        tail["guard"],
        "ungraded code",
        tail["ungraded"],
        "harder",
        tail["harder"],
    )
