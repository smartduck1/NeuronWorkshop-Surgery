"""Compare stock runs, flag lost wins on exact prompt pairs, and trace per-question changes."""

import argparse
from pathlib import Path
from collections import defaultdict
from wsp_eval import matched, contrast, registry, load, clock_summary
from wsp_verdict import read, require
from wsp_deck import sha, write
from wsp_search import PRIMARY, coordinates
from wsp_dose import split
from wsp_witness import snapshot


def complete_sets(items, rows):
    blocks = defaultdict(list)
    by_key = {i["id"]: i for i in items}
    for r in rows:
        blocks[r["block"]].append(by_key[r["id"]])
    require(len(blocks) == 32 and all(len(v) == 3 for v in blocks.values()), "incomplete hard set")
    passed = lambda key: {b for b, v in blocks.items() if all(all(i[key]) for i in v)}
    x, y = passed("x"), passed("y")
    return dict(
        n=len(blocks), before=len(x), after=len(y), fixed=sorted(y - x), lost=sorted(x - y)
    )


def paired(root, orders, src, dst, hard=False):
    m = matched(orders, src, dst)
    for i in m["items"]:
        i["strict"] = [[o[p][i["id"]]["strict"] for o in orders] for p in (src, dst)]
    if hard:
        m["blocks"] = complete_sets(m["items"], read(root / "suites/hard.json"))
    return m


def q_runs(root, rt, include_holdout=False):
    x = load(root, "validation", rt)
    runs = {k[3:]: v for k, v in x.items()}
    for path in sorted((root / "plans").glob("round*.json")):
        allprofiles = load(root, path.stem, rt)
        for s in read(path):
            other = allprofiles[s["folder"]]
            require(not set(other) & set(runs[s["suite"]]), "repeated validation profile")
            runs[s["suite"]].update(other)
    if include_holdout:
        b = load(root, "blindtest", rt)
        runs["blind"] = b["heldout"]
        runs["blindrev"] = b["heldrev"]
    return runs


def compare(root, runs, src, dst, blind=False):
    result = {
        "direct": paired(root, [runs["direct"], runs["reverse"]], src, dst),
        "hard": paired(root, [runs["hard"], runs["inverted"]], src, dst, True),
        "follow": paired(root, [runs["follow"]], src, dst),
    }
    if blind:
        result["blind"] = paired(root, [runs["blind"], runs["blindrev"]], src, dst)
    return result


def summary(comp):
    return {k: dict(**m["stats"]["all"], blocks=m.get("blocks")) for k, m in comp.items()}


def merged(comp):
    allrows = {}
    for run, m in comp.items():
        for item in m["items"]:
            k = item["id"]
            if k in allrows:
                require(
                    all(item[g] == allrows[k][g] for g in ("prompt", "expected")),
                    "changed question " + k,
                )
                for col in ("x", "y", "before", "after"):
                    allrows[k][col] += item[col]
            else:
                allrows[k] = {
                    g: (list(item[g]) if g in ("x", "y", "before", "after") else item[g])
                    for g in ("id", "prompt", "group", "expected", "x", "y", "before", "after")
                }
    return allrows


def assess(comp):
    data = merged(comp)
    repaired = sorted(k for k, v in data.items() if not any(v["x"]) and all(v["y"]))
    risks = sorted(k for k, v in data.items() if all(v["x"]) and not all(v["y"]))
    return dict(
        n=len(data),
        stable_before=sum(all(v["x"]) for v in data.values()),
        stable_after=sum(all(v["y"]) for v in data.values()),
        fixed=repaired,
        risks=risks,
        unstable=sorted(
            k for k, v in data.items() if len(set(v["x"])) > 1 or len(set(v["y"])) > 1
        ),
        any_loss=sorted({i["id"] for panel in comp.values() for i in panel["items"] if i["risk"]}),
    )


def rank(root, runs):
    output = []
    for name in sorted(set(runs["direct"]) - {"orig", "full"}):
        a, b = [assess(compare(root, runs, p, name)) for p in ("orig", "full")]
        d = merged(compare(root, runs, "full", name))
        primary = [k for k in PRIMARY if not all(d[k]["y"])]
        output.append(
            dict(
                name=name,
                priority_misses=primary,
                c7=b,
                original=a,
                edits=sum(coordinates(split(name)[0])),
            )
        )
    return sorted(
        output,
        key=lambda r: (
            len(r["priority_misses"]),
            len(r["c7"]["any_loss"]),
            len(r["original"]["any_loss"]),
            -r["c7"]["stable_after"],
            r["edits"],
            r["name"],
        ),
    )


def decision(root, runs):
    board = rank(root, runs)
    require(board and not board[0]["priority_misses"], "no valid repair on the priority questions")
    return dict(
        name=board[0]["name"],
        policy=sha(root / "policy.json"),
        criterion="Preserve six primary answers, minimize losses against C7 then the bundled profile, maximize stable passes, then minimize group edits.",
        candidates=board,
        inputs={
            k: v
            for k, v in snapshot(root).items()
            if not k.startswith(("heldout/", "heldrev/", "plans/blindtest"))
        },
    )


def verify_holdout(root, runs):
    saved = read(root / "decision.json")
    require(decision(root, runs) == saved, "changed pre-holdout selection")
    winner = saved["name"]
    studies = read(root / "plans/blindtest.json")
    require(
        [(s["folder"], s["suite"], s["profiles"]) for s in studies]
        == [
            ("heldout", "blind", ["full", "orig", winner]),
            ("heldrev", "blindrev", [winner, "orig", "full"]),
        ],
        "holdout changed",
    )
    return winner


def clocks(root, rt):
    early = clock_summary(root, rt)
    older = load(root, "timing", rt)["timing"]
    ans = load(root, "twenty", rt)
    timing = ans["twentytiming"]
    live = ans["twentylive"]
    summaries = {}
    for p, row in early["profiles"].items():
        ref = timing[f"{p}/clockbase/None/20/0"]
        fixed = {
            str(ms): contrast(ref, timing[f"{p}/clock20/None/{ms}/0"])
            for ms in [10, 20, 50, 100, 200, 500]
        }
        escape = {
            str(ms): contrast(
                older[f"{p}/clockbase/None/{ms}/0"], timing[f"{p}/clock20/wall/{ms}/0"]
            )
            for ms in [10, 500]
        }
        tests = [live[f"{p}/ink20/None/0/{j}"] for j in (0, 1)]
        jitter = contrast(*tests)
        summaries[p] = dict(
            fixed=fixed,
            escape=escape,
            jitter=jitter,
            wall_jitter=row["physical"]["wall"],
            wall_change=row["positive"],
            scores=[sum(c["ok"] for c in t.values()) for t in tests],
            reference={
                k: dict(prompt=v["prompt"], expected=v["expected"], answer=v["answer"], ok=v["ok"])
                for k, v in ref.items()
            },
        )
    passed = early["passed"] and all(
        not any(
            v["token_diff"] for v in [*t["fixed"].values(), *t["escape"].values(), t["jitter"]]
        )
        and t["wall_jitter"]["token_diff"]
        for t in summaries.values()
    )
    q = load(root, "quality", rt)
    broad = [
        dict(
            wall=q["quality" + s]["3/inkstable/wall/0/0"],
            step50=q["quality" + s]["3/inkstable/None/0/0"],
            step20=ans["twenty" + s]["3/ink20/None/0/0"],
        )
        for s in ("direct", "reverse")
    ]
    report = {k: paired(root, broad, "wall", k) for k in ("step20", "step50")}
    delays = load(root, "slow", rt)
    comparison = {}
    for i, s in enumerate(("direct", "reverse")):
        comparison[s] = {}
        for label, m in (("wall", "wall"), ("step20", "None")):
            timed = delays["slow" + s][f"3/ink20/{m}/0/1"]
            comparison[s][label] = contrast(broad[i][label], timed)
            if label == "step20" and comparison[s][label]["token_diff"]:
                passed = False
    return dict(verified=bool(passed), profiles=summaries, comparisons=report, delays=comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "freeze", "final", "inkling", "trace"])
    p.add_argument("--case", default="python12")
    a = p.parse_args()
    r = Path.cwd()
    rt = registry(r)
    if a.action == "inkling":
        c = clocks(r, rt)
        print("Clock contract", c["verified"])
        for k, v in c["profiles"].items():
            print(
                k,
                "real changes",
                v["jitter"]["token_diff"],
                "simulated",
                {ms: len(x["token_diff"]) for ms, x in v["fixed"].items()},
            )
        print(c["comparisons"]["step20"]["stats"])
    else:
        final = a.action in ("trace", "final")
        x = q_runs(r, rt, final)
        if a.action == "trace":
            name = verify_holdout(r, x)
            for s, batch in x.items():
                if a.case in batch["orig"]:
                    print(s, batch["orig"][a.case]["prompt"])
                    for key, run in batch.items():
                        z = run[a.case]
                        print(key, repr(z["answer"]), z["ok"], "reference", z["expected"])
        elif final:
            name = verify_holdout(r, x)
            for p in ("orig", "full"):
                m = compare(r, x, p, name, True)
                print(p, assess(m), m["blind"]["stats"]["all"])
        else:
            board = rank(r, x)
            for row in board:
                print(
                    row["name"],
                    "priority",
                    row["priority_misses"],
                    "C7",
                    row["c7"],
                    "original losses",
                    row["original"]["any_loss"],
                )
            if a.action == "freeze":
                require(
                    not (r / "plans/blindtest.json").exists() and not (r / "heldout").exists(),
                    "holdout already opened",
                )
                d = decision(r, x)
                write(r / "decision.json", d)
                print("frozen", d["name"], sha(r / "decision.json"))
