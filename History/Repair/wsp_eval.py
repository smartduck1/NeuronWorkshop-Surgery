"""Read-only, CPU-only paired replay. Each result must belong to its planned profile and suite."""

import json, re
from pathlib import Path
from wsp_deck import sha
from wsp_review import review
from wsp_verdict import read, batch, require, grade, sign, REFERENCE, PLAN
from wsp_splice import BASE, LABEL

RUNTIME = "71fae66e934c6d09f01d3c9fc42d8992b564e625b629e1050997a897b6f93a90"


def raw(folder):
    return [json.loads(s) for s in (folder / "raw.jsonl").read_bytes().splitlines()]


def registry(root):
    require(
        sha(root / "deck/reference.json") == REFERENCE and sha(root / "deck/plan.json") == PLAN,
        "changed parent record",
    )
    require(sha(root / "runtime.json") == RUNTIME, "unregistered model/runtime")
    rt = read(root / "runtime.json")
    require(
        sha(root / "wsp_dose.py")
        == "b580d19ca33a7e4bf74d1afa2272a07a2212fa9ea23467e96c5d90b38c457dc2"
        and sha(root / "suites/challenge.json")
        == "11ec00f10d42f1704c16c899625ef59e606af14d01b2070f05c23085dd052d76",
        "incorrect interpolation study",
    )
    require(
        sha(root / "runtime_extra.json")
        == "06235205a030e4cba7b23b6c315d7bac9481cfc9c115fddbb628021cf2cc09bc",
        "changed second runtime",
    )
    rt["hashes"].update(read(root / "runtime_extra.json"))
    for key, d in rt["hashes"].items():
        if key.endswith(".py"):
            require(sha(root / key) == d, "changed driver " + key)
    require(sha(root / "policy.json") == rt["policy"], "changed evaluation policy")
    for name, d in read(root / "policy.json")["suites"].items():
        require(sha(root / "suites" / (name + ".json")) == d, "changed suite " + name)
    return rt


def check(root, study, profile, rt, custom=None):
    ref = read(root / "deck/reference.json")
    suite = root / "suites" / (study["suite"] + ".json")
    require(sha(suite) == study["digest"], "different suite")
    rows = read(suite)
    q = study["family"] == "q"
    extra = {}
    if q:
        arm = "q0" if profile == "orig" else "q3"
        tag = arm + profile
        use = ref[arm]
        rec = read(root / "recipes" / (profile + ".json"))
        w = use["weights"].copy()
        w.pop(BASE if arm == "q0" else LABEL + ".safetensors")
        w[profile + ".safetensors"] = rec["sha256"]
        require(
            rec["base"] == ref["q0"]["weights"][BASE]
            and rec["donor"] == ref["q3"]["weights"][LABEL + ".safetensors"]
            and rec["name"] == profile,
            "wrong parents",
        )
        exe = "strata-q4-lite.exe"
        delay = False
        ms = clock = None
    else:
        p, exe, clock, ms, delay = profile
        use = ref["i" + p]
        tag = "i" + p + ("delay" if delay else "plain") + exe + (clock or "default") + str(ms)
        w = use["weights"]
        if ms:
            extra["bench"] = "fixed"
    path = root / study["folder"] / tag
    hashes = rt["hashes"]
    cfg = dict(
        use,
        weights=w,
        engine=hashes[exe],
        clock=clock,
        ms=ms or None,
        jitter=bool(delay),
        driver=hashes["wsp_driver.py"],
        suite=sha(suite),
        **extra,
    )
    batch(path, cfg, rows)
    log = (path / "engine.log").read_text(encoding="utf8", errors="replace")
    if not q:
        if exe != "clockbase":
            mode = "logical-20ms" if exe in ("clock20", "ink20") else "logical-50ms"
            require(
                re.findall(r"\[WSP-CLOCK\] model=(\S+) telemetry=wall", log)
                == ["wall" if clock == "wall" else mode],
                "clock mode not confirmed",
            )
        if ms:
            resets = list(map(int, re.findall(r"\[WSP-BENCH\] reset=(\d+)", log)))
            require(
                re.findall(r"\[WSP-CLOCK\] ms=(\d+)", log) == [str(ms)]
                and len(resets) >= len(rows)
                and resets == list(range(1, len(resets) + 1)),
                "instrumentation failure",
            )
    results = {}
    for i, (c, r) in enumerate(zip(rows, raw(path), strict=True)):
        key = c["id"]
        require(
            key not in results
            and r["pause"] == ((2.15 if i == 0 else 0.18 if i % 3 == 1 else 0.04) if delay else 0),
            "case or delay drift",
        )
        stop = r["done"].split()[5]
        ok, why = review(c, r["answer"], stop)
        results[key] = dict(
            id=key,
            prompt=c["prompt"],
            expected=c["expected"],
            group=c["group"],
            split=c.get("split", "sample"),
            answer=r["answer"],
            ok=int(ok),
            strict=int(grade(c, r["answer"], stop)[0]),
            why=why,
            tokens=r["ids"],
            pause=r["pause"],
        )
    return results


def load(root, name, rt):
    studies = read(root / "plans" / (name + ".json"))
    allruns = {}
    for s in studies:
        runs = {}
        for p in s["profiles"]:
            tag = p if isinstance(p, str) else "/".join(map(str, p))
            require(tag not in runs, "duplicate profile")
            runs[tag] = check(root, s, p, rt)
        require(s["folder"] not in allruns, "duplicate batch")
        allruns[s["folder"]] = runs
    return allruns


def contrast(a, b):
    require(
        set(a) == set(b)
        and all(
            (a[k]["prompt"], a[k]["expected"]) == (b[k]["prompt"], b[k]["expected"]) for k in a
        ),
        "unpaired",
    )
    return dict(
        n=len(a),
        before=sum(v["ok"] for v in a.values()),
        after=sum(v["ok"] for v in b.values()),
        token_diff=[k for k in a if a[k]["tokens"] != b[k]["tokens"]],
        fixes=[k for k in a if a[k]["ok"] < b[k]["ok"]],
        losses=[k for k in a if a[k]["ok"] > b[k]["ok"]],
        correct_rewrites=[
            k for k in a if a[k]["ok"] == b[k]["ok"] == 1 and a[k]["answer"] != b[k]["answer"]
        ],
    )


def clock_summary(root, rt):
    timing = load(root, "timing", rt)["timing"]
    live = load(root, "live", rt)["live"]
    results = {}
    for p in "03":

        def get(exe, ms, clock=None):
            return timing[f"{p}/{exe}/{clock}/{ms}/0"]

        def get_live(clock, d):
            return live[f"{p}/inkstable/{clock}/0/{d}"]

        ref = get("clockbase", 50)

        def compact(x):
            return {k: dict(answer=r["answer"], ok=r["ok"]) for k, r in x.items()}

        coupled = {str(ms): compact(get("clockbase", ms)) for ms in (10, 50, 500)}
        stable = {
            str(ms): contrast(ref, get("clockfixed", ms)) for ms in (10, 20, 50, 100, 200, 500)
        }
        wall = {
            str(ms): contrast(get("clockbase", ms), get("clockfixed", ms, "wall"))
            for ms in (10, 500)
        }
        changes = contrast(get("clockbase", 10), get("clockbase", 500))
        real = {str(m): contrast(get_live(m, 0), get_live(m, 1)) for m in (None, "wall")}
        results[p] = dict(
            old=coupled,
            reference={
                k: dict(prompt=v["prompt"], expected=v["expected"]) for k, v in ref.items()
            },
            stable=stable,
            wall=wall,
            positive=changes,
            physical=real,
            live_scores={
                str(m): [sum(x["ok"] for x in get_live(m, j).values()) for j in (0, 1)]
                for m in (None, "wall")
            },
        )
    passed = all(
        not any(
            v["token_diff"]
            for v in [*t["stable"].values(), *t["wall"].values(), t["physical"]["None"]]
        )
        and (t["positive"]["fixes"] or t["positive"]["losses"])
        for t in results.values()
    )
    return dict(profiles=results, passed=bool(passed))


def matched(orders, src, dst):
    require(orders and all(src in o and dst in o for o in orders), "missing profiles")
    runs = [(o[src], o[dst]) for o in orders]
    for a, b in runs:
        contrast(a, b)
    for a, b in runs[1:]:
        contrast(runs[0][0], a)
    keys = [k for k, c in runs[0][0].items() if c["split"] != "echo"]
    stats = {}
    items = []
    for k in keys:
        c = runs[0][0][k]
        vals = [[x[j][k] for x in runs] for j in (0, 1)]
        x, y = [[v["ok"] for v in t] for t in vals]
        change = (
            "fixed"
            if not any(x) and all(y)
            else "lost"
            if all(x) and not any(y)
            else "unstable"
            if min(x) != max(x) or min(y) != max(y)
            else "retained"
            if all(x)
            else "wrong"
        )
        items.append(
            dict(
                id=k,
                split=c["split"],
                group=c["group"],
                prompt=c["prompt"],
                expected=c["expected"],
                before=[v["answer"] for v in vals[0]],
                after=[v["answer"] for v in vals[1]],
                x=x,
                y=y,
                change=change,
                risk=bool(all(x) and not all(y)),
                rewrite=bool(
                    all(x + y) and any(a["answer"] != b["answer"] for a, b in zip(*vals))
                ),
            )
        )
    for split in sorted(set(x["split"] for x in items) | {"all"}):
        records = [x for x in items if split == "all" or x["split"] == split]
        totals = {
            g: sum(sum(x["y"]) - sum(x["x"]) for x in records if x["group"] == g)
            for g in {r["group"] for r in records}
        }
        pos = sum(x > 0 for x in totals.values())
        neg = sum(x < 0 for x in totals.values())
        stats[split] = dict(
            n=len(records),
            before=[sum(x["x"][i] for x in records) for i in range(len(orders))],
            after=[sum(x["y"][i] for x in records) for i in range(len(orders))],
            fixed=[r["id"] for r in records if r["change"] == "fixed"],
            lost=[r["id"] for r in records if r["change"] == "lost"],
            at_risk=[r["id"] for r in records if r["risk"]],
            unstable=sum(r["change"] == "unstable" for r in records),
            rewrites=sum(r["rewrite"] for r in records),
            wins=pos,
            losses=neg,
            p=sign(pos, neg),
        )
    return dict(stats=stats, items=items)


if __name__ == "__main__":
    root = Path.cwd()
    rt = registry(root)
    obj = clock_summary(root, rt)
    print("Timing verified", obj["passed"])
    for p, t in obj["profiles"].items():
        print(
            p,
            t["positive"]["fixes"],
            t["positive"]["losses"],
            t["live_scores"],
            {k: len(v["token_diff"]) for k, v in t["physical"].items()},
        )
