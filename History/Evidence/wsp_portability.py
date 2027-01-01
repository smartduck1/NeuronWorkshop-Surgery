"""Check which predictions and edit effects survive a change of native build and hardware."""

import argparse
import json
from pathlib import Path

from wsp_bounds import audit
from wsp_carryover import replay as replay_state
from wsp_deck import sha, write
from wsp_equivalence import equivalent, sensitivity
from wsp_verdict import read, replay, require


def compare_runs(left, right, cases):
    a, b = [read(f / "config.json") for f in (left, right)]
    require(
        a["engine"] != b["engine"] and dict(a, engine=b["engine"]) == b,
        "unmatched cross-runtime profiles",
    )
    records = [
        [json.loads(line) for line in (p / "raw.jsonl").read_bytes().splitlines()]
        for p in (left, right)
    ]
    result = dict(n=len(cases), same_tokens=0, same_text=0, grade_changes=0, changes=[])
    for c, l, r in zip(cases, *records, strict=True):
        require(c["id"] == l["id"] == r["id"], "cross-runtime order changed")
        result["same_tokens"] += int(l["ids"] == r["ids"])
        result["same_text"] += int(l["answer"] == r["answer"])
        x, y = [equivalent(c, t["answer"], t["done"].split()[5])[0] for t in (l, r)]
        if x != y:
            result["grade_changes"] += 1
            result["changes"].append(
                dict(id=c["id"], windows=l["answer"], linux=r["answer"], grades=[int(x), int(y)])
            )
    return result


def directions(win, linux):
    a, b = [{r["id"]: r for r in rows} for rows in (win, linux)]
    require(
        a.keys() == b.keys() and len(a) == len(win) == len(linux),
        "missing or duplicate item in portability analysis",
    )
    groups = {"fixed": [], "lost": [], "disagreement": [], "unstable": []}
    for k, l in a.items():
        r = b[k]
        require(
            (l["prompt"], l["expected"], l["split"]) == (r["prompt"], r["expected"], r["split"]),
            "changed target",
        )
        if l["split"] != "fresh":
            continue
        if "unstable" in (l["change"], r["change"]):
            groups["unstable"].append(k)
        elif l["change"] != r["change"]:
            groups["disagreement"].append(k)
        elif l["change"] in ("fixed", "lost"):
            groups[l["change"]].append(k)
    return groups


def portable_edges(windows, linux):
    w = {r["id"]: r["values"] for r in windows["cases"]}
    l = {r["id"]: r["values"] for r in linux["cases"]}
    require(w.keys() == l.keys(), "panel mismatch")
    out = []
    for i in [0, 1, 2, 3, 4, 5, 6, 7]:
        for j in range(8):
            if i >= j or (i ^ j).bit_count() != 1:
                continue
            if i not in windows["present"] or j not in windows["present"]:
                continue
            x = {k: (w[k][j] - w[k][i], l[k][j] - l[k][i]) for k in w}
            out.append(
                dict(
                    start=i,
                    end=j,
                    gains=[k for k, v in x.items() if v == (1, 1)],
                    losses=[k for k, v in x.items() if v == (-1, -1)],
                    opposite=[k for k, (a, b) in x.items() if a * b < 0],
                    one_only=[k for k, (a, b) in x.items() if bool(a) != bool(b)],
                )
            )
    return out


def run(root, linux_cube, linux_results):
    win = root / "windows"
    require(
        (root / "deck/runtime.json").is_file() and not (win / "deck/runtime.json").exists(),
        "expected two distinct runtime plans",
    )
    strict = replay(win / "deck", win / "trials")
    sem = sensitivity(win / "deck", win / "trials")
    measured = audit(win / "deck", root / "panel.json", root / "cube_recipes", win / "ablation")
    require(measured["missing"] == [1], "unexpected Windows coverage")
    replay_state(win / "deck", win / "state", root / "bench/isolation.patch")
    require(
        sha(root / "state/cases.json") == sha(win / "state/cases.json"), "control prompts differ"
    )
    suites = {
        sha(root / k): read(root / k)
        for k in ["state/cases.json", "panel.json", "deck/a.json", "deck/b.json"]
    }
    arms = {}
    for receipt in sorted(win.glob("*/*/receipt.json")):
        f = receipt.parent
        key = f.relative_to(win)
        suite = read(f / "config.json")["suite"]
        arms[key.as_posix()] = compare_runs(f, root / key, suites[suite])
    require(len(arms) == 29, "cross-runtime coverage")
    totals = {}
    for k, prefix in [
        ("Qwen main", "trials/q"),
        ("Inkling main", "trials/i"),
        ("Qwen selected", "ablation/"),
        ("Inkling unsplit", "state/"),
    ]:
        rows = [v for name, v in arms.items() if name.startswith(prefix)]
        totals[k] = {
            field: sum(r[field] for r in rows)
            for field in ["n", "same_tokens", "same_text", "grade_changes"]
        }
    return dict(
        strict=strict,
        semantic=sem,
        windows_bounds=measured,
        arms=arms,
        totals=totals,
        agreement={f: directions(sem[f]["cases"], linux_results[f]["cases"]) for f in "iq"},
        edges=portable_edges(measured, linux_cube),
        note="The operating system, build, timing, memory policy and GPU differ. These are matched observations, not a causal attribution to one hardware feature.",
    )


if __name__ == "__main__":
    from wsp_cube import replay as cube

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    args = p.parse_args()
    d = args.root
    data = run(
        d,
        cube(d / "deck", d / "panel.json", d / "cube_recipes", d / "ablation"),
        sensitivity(d / "deck", d / "trials"),
    )
    write(args.out, data)
    print(data["totals"])
