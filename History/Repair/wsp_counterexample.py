"""Generate a follow-up from specific failures. Pinned old suites only. Never use the holdout."""

from pathlib import Path
import argparse, json, re
from wsp_deck import write
from wsp_verdict import read, require, batch
from wsp_review import review
from wsp_eval import registry, load, matched
from wsp_search import coordinates, PRIMARY, GUARDS
from wsp_scan import inspect


def vulnerable(root):
    trial = load(root, "validation", registry(root))
    current = read(root / "plans/champions.json")[0]["profiles"][0]
    cases = {}
    c7 = set()
    orig = set()
    gain = set()
    loss = set()
    for suites in [("direct", "reverse"), ("hard", "inverted"), ("follow",)]:
        orders = [trial["val" + s] for s in suites]
        for c in read(root / "suites" / (suites[0] + ".json")):
            if c.get("split") == "echo":
                continue
            k = c["id"]
            if k in cases:
                require(
                    cases[k]["prompt"] == c["prompt"] and cases[k]["expected"] == c["expected"],
                    "case identity conflict",
                )
            cases[k] = c
        for profile, target in [("full", c7), ("orig", orig)]:
            m = matched(orders, profile, current)
            target.update(i["id"] for i in m["items"] if all(i["x"]))
            loss.update(m["stats"]["all"]["at_risk"])
            gain.update(m["stats"]["all"]["fixed"])
    # Re-test every observed difference and all priority cases, including the two parents' disagreements.
    keys = list(
        dict.fromkeys(
            PRIMARY
            + sorted(loss & c7)
            + sorted(c7 - orig)
            + sorted(orig - c7)
            + sorted(gain)
            + GUARDS
        )
    )
    return [cases[k] for k in keys], set(keys) & c7, set(keys) & orig


def design(root, names, challenge=False):
    cases, c7, orig = vulnerable(root)
    if challenge:
        order = [
            "new_binary3",
            "python12",
            "stars2",
            "binary2",
            "equalkeys04",
            "stars1",
            "table2",
            "reverse2",
        ]
        cases = sorted(cases, key=lambda c: order.index(c["id"]) if c["id"] in order else 100)
    items = []
    require(len(set(names)) == len(names) and names, "duplicate or empty")
    for i, n in enumerate(names):
        for j, c in enumerate(cases):
            k = c["id"]
            items.append(
                dict(
                    c,
                    id=str(i) + "-" + k,
                    question=k,
                    variant=n,
                    index=i,
                    critical=k in PRIMARY or (challenge and k in ("new_binary3", "equalkeys04")),
                    last=j == len(cases) - 1,
                )
            )
    return dict(
        variants=names,
        items=items,
        protect=sorted(c7),
        baseline=sorted(orig),
        questions=[c["id"] for c in cases],
    )


def choose(root, limit=40):
    data = inspect(root, "refine")
    candidates = {r["name"]: r for r in data["finalists"] + inspect(root, "sweep")["finalists"]}
    ordered = sorted(
        candidates,
        key=lambda k: (
            len(candidates[k]["guard_misses"]),
            -candidates[k]["score"],
            candidates[k]["swaps"],
            k,
        ),
    )
    selected = []
    if ordered:
        selected.append(ordered.pop(0))
    while ordered and len(selected) < limit:

        def distance(k):
            return min(
                sum(a != b for a, b in zip(coordinates(k), coordinates(i))) for i in selected
            )

        j = max(range(len(ordered)), key=lambda j: distance(ordered[j]) - 0.15 * j)
        selected.append(ordered.pop(j))
    return selected


def score(plan, name, answers):
    missed = [k for k in PRIMARY if answers.get(k) != 1]
    missing = sorted(set(plan["questions"]) - set(answers))
    risk = [k for k in plan["protect"] if answers.get(k) == 0]
    base = [k for k in plan["baseline"] if answers.get(k) == 0]
    return dict(
        name=name,
        missing=missing,
        priority_failures=missed,
        losses=risk,
        baseline_losses=base,
        gained=[k for k in answers if answers[k] and k not in plan["protect"]],
        score=sum(answers.values()),
        size=sum(coordinates(name)),
    )


def replay(root, name):
    plan = read(root / "scans" / (name + ".json"))
    require(
        plan == design(root, plan["variants"], name in ("bridge", "rescue")),
        "counterexample plan has drifted",
    )
    f = root / name / "q3scan"
    rows = list(map(json.loads, (f / "raw.jsonl").read_bytes().splitlines()))
    marks = re.findall(
        r"\[WSP-SWITCH\] ([01]{36})",
        (f / "engine.log").read_text(encoding="utf8", errors="replace"),
    )
    require(len(marks) == len(rows), "mask count")
    skip = None
    tests = []
    output = {}
    for case in plan["items"]:
        if case["index"] == skip:
            continue
        n = case["variant"]
        j = len(tests)
        require(j < len(rows), "missing result")
        r = rows[j]
        require(
            r["id"] == case["id"]
            and r["variant"] == n
            and marks[j] == r["bits"] == "".join(map(str, coordinates(n))),
            "wrong edit",
        )
        tests.append(case)
        ok = int(review(case, r["answer"], r["done"].split()[5])[0])
        output.setdefault(n, {})[case["question"]] = ok
        if not ok and case["critical"]:
            skip = case["index"]
    batch(f, read(f / "config.json"), tests)
    ranked = sorted(
        [score(plan, k, a) for k, a in output.items()],
        key=lambda x: (
            bool(x["missing"] or x["priority_failures"]),
            len(x["losses"]),
            len(x["baseline_losses"]),
            -x["score"],
            x["size"],
            x["name"],
        ),
    )
    return dict(
        tested=len(tests), candidates=len(output), questions=plan["questions"], ranked=ranked
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("name")
    a.add_argument("--plan", action="store_true")
    a.add_argument("--limit", type=int, default=40)
    args = a.parse_args()
    root = Path.cwd()
    require(re.fullmatch("[a-z]+", args.name), "invalid trial name")
    if args.plan:
        data = design(root, choose(root, args.limit))
        write(root / "scans" / (args.name + ".json"), data)
        print(data["questions"], len(data["variants"]), len(data["items"]))
    else:
        from wsp_witness import scancheck

        d = scancheck(root, args.name, registry(root))
        print(d["tested"], d["candidates"], d["ranked"][:4])
