"""Check the trial records and print all test-set means. No PyTorch dependency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

FILES = [
    "base",
    "growth",
    "retention",
    "confirm",
    "feedback",
    "votes",
    "combined",
    "transfer",
    "precision",
    "routes",
]


def require(condition, field):
    if not condition:
        raise ValueError(f"Inconsistent record for {field}")


def table(title, runs, refs, keys):
    print(f"\n## {title}\n")
    print(
        "| Trial | Old loss | New loss | Old accuracy | New accuracy | Both losses better |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for k in ["baseline", *keys]:
        rows = {s: v[k]["test"] for s, v in runs.items()} if k != "baseline" else refs
        for sample in rows.values():
            for side in ("old", "new"):
                a = sample[side]
                require(
                    a["n"] == 8175
                    and a["nll"] > 0
                    and a["accuracy"] == a["correct"] / a["n"],
                    k,
                )
        scores = [
            mean(row[side][field] for row in rows.values())
            for field in ["nll", "accuracy"]
            for side in ["old", "new"]
        ]
        wins = sum(
            all(rows[s][t]["nll"] < refs[s][t]["nll"] for t in ["old", "new"])
            for s in rows
        )
        count = f"{wins}/5" if k != "baseline" else "—"
        print(
            f"| {k} | {scores[0]:.6f} | {scores[1]:.6f} | {scores[2]:.3%} | {scores[3]:.3%} | {count} |"
        )


def main(folder):
    logs = {
        k: json.loads((folder / (k + ".json")).read_text(encoding="utf-8"))
        for k in FILES
    }
    require(len({v["corpus"] for v in logs.values()}) == 1, "corpus")
    runs = {k: v["runs"] for k, v in logs.items()}
    first = {s: v["test"] for s, v in runs["base"].items()}
    second = {s: v["base"] for s, v in runs["confirm"].items()}
    require(len(first) == len(second) == 5 and set(first).isdisjoint(second), "seeds")
    for k, v in runs.items():
        require(logs[k]["experiment"] == k, k)
        require(set(v) == set(second if k in ("confirm", "transfer") else first), k)
    for s, row in runs["confirm"].items():
        for name, result in row.items():
            if name in ("pair", "base"):
                continue
            for side, t in result["changes"].items():
                require(sum(t.values()) == 8175, name)
                require(
                    t["stayed_correct"] + t["losses"] == second[s][side]["correct"],
                    name,
                )
                require(
                    t["stayed_correct"] + t["gains"] == result["test"][side]["correct"],
                    name,
                )
    for s, r in runs["routes"].items():
        require(
            r["test"] == runs["retention"][s]["split_all_anchor"]["test"], "replication"
        )
    for s, row in runs["precision"].items():
        for k, v in row.items():
            require(v["bytes"] == (28293 if "mixed" in k else 61989), k)
            require(abs(v["bpw"] - 8 * v["bytes"] / 100736) < 1e-9, k)
    print("# Measured next-character prediction\n")
    print(
        "Lower cross-entropy loss in nats is better. Accuracy counts exact top choices. Each row averages five seeds. The last column counts seeds that beat their own starting model on both losses. These are descriptive results on a shared text split."
    )
    for k in (
        "growth",
        "retention",
        "confirm",
        "feedback",
        "votes",
        "combined",
        "transfer",
        "precision",
    ):
        names = [
            name
            for name in next(iter(runs[k].values()))
            if name not in ("pair", "base")
        ]
        table(k, runs[k], second if k in ("confirm", "transfer") else first, names)
    print("\n## Individual choice changes in the independent check\n")
    print(
        "| Trial | Old gains | Old losses | New gains | New losses |\n|---|---:|---:|---:|---:|"
    )
    for k in next(iter(runs["confirm"].values())):
        if k in ("pair", "base"):
            continue
        counts = [
            sum(v[k]["changes"][side][field] for v in runs["confirm"].values())
            for side in ("old", "new")
            for field in ("gains", "losses")
        ]
        print("|", k, "|", " | ".join(map(str, counts)), "|")
    print("\n## BranchFlow read measurements\n")
    print(
        "| Revision | Active rows | Pages touched | Bytes read per character | Different choices vs dense revision |\n|---|---:|---:|---:|---:|"
    )
    for k in ("original", "mixed_dequantized", "grown"):
        rows = [v[k][side] for v in runs["routes"].values() for side in ("old", "new")]

        def total(field, items=rows):
            return sum(v[field] for v in items)

        require(total("calls") == 3840 and total("read_bytes") % 4096 == 0, k)
        print(
            f"| {k} | {total('rows_active') / total('rows_total'):.3%} | {total('pages_touched') / total('pages_total'):.3%} | {total('read_bytes') / total('calls'):,.1f} | {total('changed_choices')} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).parent / "evidence"
    )
    main(parser.parse_args().folder)
