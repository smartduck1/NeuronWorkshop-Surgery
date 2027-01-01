"""Flag unusually slow prompt processing on matched requests, independently of answer correctness."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from wsp_deck import sha, write
from wsp_verdict import read, require


def summarize(records, factor=3.0, floor_ms=1000.0):
    require(
        factor > 1 and math.isfinite(factor) and math.isfinite(floor_ms) and floor_ms >= 0,
        "invalid limits",
    )
    by_question = defaultdict(list)
    for r in records:
        key = (r["study"], r["engine"], r["id"], r["tokens"])
        by_question[key].append(r)
    alerts = []
    for (study, engine, question, tokens), group in by_question.items():
        if len(group) < 3:
            continue
        for row in group:
            others = [v["prompt_ms"] for v in group if v["run"] != row["run"]]
            if len(others) < 2:
                continue
            reference = median(others)
            if (
                row["prompt_ms"] >= factor * reference
                and row["prompt_ms"] - reference >= floor_ms
            ):
                alerts.append(
                    dict(
                        study=study,
                        run=row["run"],
                        id=question,
                        prompt_ms=row["prompt_ms"],
                        reference_ms=reference,
                        factor=round(row["prompt_ms"] / max(0.05, reference), 2),
                        wall_s=row["wall_s"],
                    )
                )
    alerts.sort(key=lambda x: -x["factor"])
    return dict(
        rows=len(records),
        factor=factor,
        floor_ms=floor_ms,
        alerts=alerts,
        flagged_runs=sorted(set(x["run"] for x in alerts)),
        note="Peer median excludes the tested run. Alerts flag delays, not their causes. No scores are changed. Shared-machine timings cannot establish a speedup.",
    )


def audit(paths):
    records = []
    for p in paths:
        cfg = read(p / "config.json")
        require(
            sha(p / "raw.jsonl") == read(p / "receipt.json")["raw"], "mismatched timing records"
        )
        for line in (p / "raw.jsonl").read_bytes().splitlines():
            raw = json.loads(line)
            end = raw["done"].split()
            require(
                len(end) >= 6
                and end[0] == "DONE"
                and int(end[2]) > 0
                and all(math.isfinite(float(x)) and float(x) >= 0 for x in end[3:5]),
                "timing record",
            )
            records.append(
                dict(
                    study=p.parent.name,
                    engine=cfg["engine"],
                    run=p.name,
                    id=raw["id"],
                    tokens=int(end[2]),
                    prompt_ms=float(end[3]),
                    wall_s=raw["seconds"],
                )
            )
    return summarize(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    a = p.parse_args()
    result = audit(
        sorted(t.parent for folder in a.folders for t in folder.glob("*/receipt.json"))
    )
    write(a.out, result)
    print(len(result["alerts"]), result["flagged_runs"])
