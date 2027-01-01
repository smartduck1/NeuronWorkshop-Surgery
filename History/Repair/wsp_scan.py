"""Design and validate early-exit experiments on coda masks. A skipped answer is never a pass."""

import random, json, re
from collections import Counter
from pathlib import Path
from wsp_verdict import require, read, batch
from wsp_deck import sha, write
from wsp_search import PRIMARY, observations, normalize, coordinates, propose, rank
from wsp_review import review


def generate(root, seed=724187, limit=520):
    known = observations(root, ["discovery"])
    proposals = propose(known, 24, seed=seed)
    seen = {coordinates(k) for k in known if k not in ("base", "orig")}
    result = []

    def add(name):
        code = coordinates(name)
        if code not in seen:
            result.append(normalize(code))
            seen.add(code)

    for m in ["m", "mo", "amo", "am"]:
        for width in [4, 6, 2, 8, 10, 3, 5, 7, 9, 1, 11]:
            for start in range(28, 41 - width):
                add(m + str(start) + "to" + str(start + width - 1))
        for i in range(28, 40):
            b = list(coordinates(m + "28to39"))
            b[(i - 28) * 3 : (i - 27) * 3] = [0] * 3
            add(normalize(b))
    for row in proposals:
        add(row["name"])
    rng = random.Random(seed)
    rng.shuffle(result)
    while len(result) < limit:
        scales = (rng.uniform(0, 0.5), rng.uniform(0.2, 0.9), rng.uniform(0, 0.6))
        add(normalize([int(rng.random() < scales[i % 3]) for i in range(36)]))
    return result[:limit]


def design(root, variants, control=False):
    bykey = {x["id"]: x for x in read(root / "suites/screen.json")}
    order = (
        list(bykey)
        if control
        else ["python12", "binary2", "stars2", "stars1", "table2", "reverse2"]
        + [x for x in bykey if x not in PRIMARY]
    )
    items = []
    for n, name in enumerate(variants):
        for question in order:
            items.append(
                dict(
                    bykey[question],
                    id=str(n) + "-" + question,
                    variant=name,
                    index=n,
                    question=question,
                    critical=question in PRIMARY and not control,
                    last=question == order[-1],
                )
            )
    return dict(items=items, variants=variants, control=control)


def inspect(root, name):
    suite = root / "scans" / (name + ".json")
    plan = read(suite)
    require(
        plan == design(root, plan["variants"], plan["control"]), "scan plan or questions changed"
    )
    folder = root / name / "q3scan"
    cfg = read(folder / "config.json")
    require(
        cfg["suite"] == sha(suite) and cfg["driver"] == sha(root / "wsp_scout.py"),
        "scan configuration",
    )
    records = list(map(json.loads, (folder / "raw.jsonl").read_bytes().splitlines()))
    logs = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
    marks = re.findall(r"\[WSP-SWITCH\] ([01]{36})", logs)
    require(len(marks) == len(records), "switch did not run exactly once for each prompt")
    skip = None
    tested = []
    results = {}
    rejected = Counter()
    resumed = []
    for case in plan["items"]:
        i = case["index"]
        key = case["variant"]
        if i == skip:
            continue
        r = records[len(tested)]
        require(
            r["id"] == case["id"]
            and r["variant"] == key
            and marks[len(tested)] == r["bits"] == "".join(map(str, coordinates(key))),
            "mask did not match evidence",
        )
        tested.append(case)
        ok = int(review(case, r["answer"], r["done"].split()[5])[0])
        if plan["control"]:
            cold = root / "discovery" / ("q3" + key) / "raw.jsonl"
            expected = next(
                x
                for x in map(json.loads, cold.read_bytes().splitlines())
                if x["id"] == case["question"]
            )
            if expected["ids"] != r["ids"]:
                resumed.append(r["id"])
        if not ok and case["critical"]:
            skip = i
            rejected[case["question"]] += 1
        results.setdefault(i, {})[case["question"]] = ok
    batch(folder, cfg, tested)
    require(len(results) == len(plan["variants"]), "missing candidate")
    completed = {plan["variants"][i]: v for i, v in results.items() if len(v) == 19}
    known = observations(root, ["discovery"])
    short = rank(dict(known, **completed))
    return dict(
        variants=len(plan["variants"]),
        tested=len(tested),
        early_only=len(results) - sum(len(v) == 19 for v in results.values()),
        rejected=dict(rejected),
        control_token_diffs=resumed,
        complete=completed,
        finalists=[r for r in short if r["name"] in completed and r["retains_all"]],
    )


if __name__ == "__main__":
    import sys

    root = Path.cwd()
    if sys.argv[1] == "design":
        (root / "scans").mkdir(exist_ok=True)
        save = root / "scans"
        write(
            save / "calib.json",
            design(root, ["full", "m28to39", "amo34to39", "amo28", "full"], True),
        )
        write(save / "sweep.json", design(root, generate(root)))
    else:
        obj = inspect(root, sys.argv[1])
        print({k: v for k, v in obj.items() if k not in ("finalists", "complete")})
        print(len(obj["finalists"]), obj["finalists"][:3])
