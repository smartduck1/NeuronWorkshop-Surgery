"""Track failures across separate branches of a checkpoint tree without claiming causality."""

from pathlib import Path
from collections import defaultdict
import argparse
from wsp_eval import registry, read, require
from wsp_casebook import q_runs, verify_holdout, compare, merged
from wsp_search import coordinates
from wsp_dose import split
from wsp_deck import sha


def classify(votes):
    require(votes and all(type(v) is int and v in (0, 1) for v in votes), "bad votes")
    return "pass" if all(votes) else "fail" if not any(votes) else "mixed"


def transition(a, b):
    if a == "mixed" or b == "mixed":
        return "unsettled"
    return {
        ("pass", "fail"): "loss",
        ("fail", "pass"): "recovery",
        ("pass", "pass"): "kept",
        ("fail", "fail"): "open",
    }[a, b]


def history(root, runs, trial):
    require(trial not in ("orig", "full"), "an edit is required")
    baseline = merged(compare(root, runs, "orig", "full"))
    alternative = merged(compare(root, runs, "full", trial))
    require(set(baseline) == set(alternative), "unpaired panels")
    cases = []
    for k, v in baseline.items():
        x = alternative[k]
        require(v["after"] == x["before"] and v["y"] == x["x"], "broken common node")
        states = [classify(val) for val in (v["x"], v["y"], x["y"])]
        events = [transition(a, b) for a, b in zip(states, states[1:])]
        recovery = events == ["loss", "recovery"]
        first_loss = next(
            (["C7 and V2", "edit"][i] for i, x in enumerate(events) if x == "loss"), None
        )
        cases.append(
            dict(
                id=k,
                group=v["group"],
                prompt=v["prompt"],
                expected=v["expected"],
                responses=[v["before"], v["after"], x["after"]],
                states=states,
                events=events,
                recovered=recovery,
                first_loss=first_loss,
            )
        )
    rec = read(root / "recipes" / (trial + ".json"))
    edges = defaultdict(list)
    for x in rec["changes"]:
        edges[x["field"] + str(x["layer"])].append(x["name"])
    require(len(edges) == sum(coordinates(split(trial)[0])), "lineage and recipe disagree")
    return dict(
        branch=trial,
        recipe=sha(root / "recipes" / (trial + ".json")),
        edits=dict(edges),
        cases=cases,
    )


def route(root, key):
    runs = q_runs(root, registry(root), True)
    selected = verify_holdout(root, runs)
    if key in runs["blind"]["full"]:
        for label in ("orig", "full", selected):
            votes = [runs[s][label][key] for s in ("blind", "blindrev")]
            print(
                label,
                classify([x["ok"] for x in votes]),
                [x["answer"] for x in votes],
                votes[0]["expected"],
            )
        return
    for name in runs["direct"]:
        if name in ("orig", "full"):
            continue
        branch = history(root, runs, name)
        row = next((c for c in branch["cases"] if c["id"] == key), None)
        require(row is not None, "unknown case")
        print(
            "Bundled/V1 -> C7/V2 ->", name, "(selected)" if name == selected else "(alternative)"
        )
        print(row["prompt"], "expected", row["expected"])
        print(row["states"], row["events"], row["responses"])
        print("Changed groups", ", ".join(branch["edits"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", nargs="?", default="python12")
    args = p.parse_args()
    route(Path.cwd(), args.key)
