"""Link each measured configuration to every one-step predecessor, including recoveries after a regression."""

import argparse
import json
from pathlib import Path

from wsp_cube import ORDER, cube, replay
from wsp_equivalence import equivalent
from wsp_history import History, canonical
from wsp_verdict import read, require, sha


def parents(tag):
    if tag == "full":
        return ["7"]
    if tag == "null":
        return ["0"]
    return [str(int(tag) ^ bit) for bit in [1, 2, 4] if int(tag) & bit]


def active_edges():
    return [(k, m) for m in map(str, range(8)) for k in parents(m)]


def capture(root, dest):
    data = replay(root / "deck", root / "panel.json", root / "cube_recipes", root / "ablation")
    dest.mkdir(exist_ok=False, parents=True)
    hist = History(dest)
    rows = read(root / "panel.json")
    hist.suite(
        "diagnostic",
        [
            dict(
                id=c["id"], group=c["group"], stimulus=c["prompt"], accept=["correct"], exact=True
            )
            for c in rows
        ],
        context=dict(
            suite=sha(root / "panel.json"),
            scores="Verified equivalents. Raw answers and targets stored in each manifest.",
            purpose="Experimental edges, not training history.",
        ),
    )
    for k in [str(i) for i in range(8)] + ["null", "full"]:
        items = read(root / "cube_recipes" / (k + ".json"))
        d = root / "ablation" / ("q3m" + k)
        raw = {r["id"]: r for r in map(json.loads, (d / "raw.jsonl").read_bytes().splitlines())}
        answers = {}
        for c in rows:
            r = raw[c["id"]]
            grade = equivalent(c, r["answer"], r["done"].split()[5])[0]
            answers[c["id"]] = "correct" if grade else "incorrect"
        if k.isdigit():
            require(
                all(
                    int(answers[r["id"]] == "correct") == r["values"][int(k)]
                    for r in data["cases"]
                ),
                "grade mismatch",
            )
        content = dict(
            tag=k,
            recipe=items,
            config=read(d / "config.json"),
            receipt=read(d / "receipt.json"),
            panel=rows,
            outputs=raw,
            grades=answers,
        )
        hist.save(
            "mask" + k,
            canonical(content),
            "Experimental configuration. Linked by single component differences.",
            parents=["mask" + i for i in parents(k)],
            params=dict(groups=cube()[k], adapter=items["sha256"]),
            suffix=".json",
        )
        hist.record("diagnostic", "mask" + k, answers)
    result = hist.doctor()
    require(result["nodes"] == len(ORDER), "incomplete graph")
    print(result)


def audit(root, ledger):
    h = History(ledger)
    h.doctor()
    panel = read(root / "panel.json")
    require(set(h.names()) == {"mask" + x for x in ORDER}, "unexpected graph nodes")
    for k in ORDER:
        name = "mask" + k
        r = json.loads(h.model(name))
        folder = root / "ablation" / ("q3m" + k)
        require(h.node(name)["parents"] == ["mask" + x for x in parents(k)], "altered graph")
        require(
            r["tag"] == k
            and r["recipe"] == read(root / "cube_recipes" / (k + ".json"))
            and r["panel"] == panel
            and r["config"] == read(folder / "config.json")
            and r["receipt"] == read(folder / "receipt.json"),
            "manifest drift",
        )
        raw = {
            s["id"]: s for s in map(json.loads, (folder / "raw.jsonl").read_bytes().splitlines())
        }
        grades = {
            c["id"]: (
                "correct"
                if equivalent(c, raw[c["id"]]["answer"], raw[c["id"]]["done"].split()[5])[0]
                else "incorrect"
            )
            for c in panel
        }
        require(
            raw == r["outputs"] and grades == r["grades"] == h.answers("diagnostic", name, True),
            "raw or grade drift",
        )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["capture", "audit"])
    p.add_argument("ledger", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    if a.action == "capture":
        capture(a.root, a.ledger)
    else:
        print(audit(a.root, a.ledger))
