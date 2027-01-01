"""Check every attribution, guard, forecast lock and fresh score using standard Python."""

import math
from statistics import correlation

from research import ROOT, call, digest, read, require
from retention_audit import paired
from transform_audit import checked_weights

BOTH = "s100+s100"
FIX = "repair+repair"


def rank(xs):
    return [sum(z < x for z in xs) + sum(z == x for z in xs) / 2 for x in xs]


def rho(xs, ys):
    return (
        round(correlation(rank(xs), rank(ys)), 4)
        if len(set(xs)) > 1 and len(set(ys)) > 1
        else None
    )


def predict(before, scan, belief, threshold):
    require(
        0 <= threshold <= 1
        and len(belief) == len(before) > 0
        and all(
            len(b) == len(belief[0]) >= 2
            and min(b) >= 0
            and abs(sum(b) - 1) < 1.0e-6
            and all(math.isfinite(v) for v in b)
            for b in belief
        ),
        "Invalid posterior or threshold",
    )
    require(
        all(
            len(col) == len(before) and all(0 <= v < len(belief[0]) for v in col)
            for col in (before, scan["left"], scan["right"], scan["both"])
        ),
        "Invalid votes",
    )
    changes = [
        i for i, (a, b) in enumerate(zip(before, scan["both"], strict=True)) if a != b
    ]
    alone = [i for i in changes if scan["left"][i] == scan["right"][i] == before[i]]
    loss = {i: belief[i][before[i]] for i in changes}
    gain = {i: belief[i][scan["both"][i]] for i in changes}
    return {
        "expected": sum(loss.values()),
        "expected_gains": sum(gain.values()),
        "expected_pair": sum(loss[i] for i in alone),
        "candidates": alone,
        "warn": [i for i in changes if loss[i] >= threshold],
        "rank": sorted(changes, key=lambda i: -loss[i]),
    }


def compare(before, scan, actual, belief, y, threshold, budget):
    forecast = predict(before, scan, belief, threshold)
    both = actual["both"]
    info = paired(before, both, y)
    lost = {i for i, t in enumerate(y) if before[i] == t != both[i]}
    wins = {i for i, t in enumerate(y) if before[i] != t == both[i]}
    only = {i for i in lost if actual["left"][i] == actual["right"][i] == before[i]}
    alerts = set(forecast["warn"])
    masked = alerts & set(forecast["candidates"])
    top = set(forecast["rank"][: math.ceil(len(forecast["rank"]) * budget)])
    net = info["gained"] - info["lost"]
    n = len(y)
    half = 1.96 * math.sqrt(
        max(0, (len(wins) + len(lost) - net**2 / n) / (n * (n - 1)))
    )
    return dict(
        **info,
        flips=len(forecast["rank"]),
        pred=forecast["expected"],
        pred_gain=forecast["expected_gains"],
        pred_pair=forecast["expected_pair"],
        flags=len(alerts),
        hit=len(lost & alerts),
        false=len(alerts - lost),
        good_flagged=len(alerts & wins),
        pair_flips=len(forecast["candidates"]),
        pair=len(only),
        pair_alert=len(masked),
        pair_hit=len(only & masked),
        missed_by_sum=sum(scan["linear"][i] == before[i] for i in lost),
        review=len(top),
        caught=len(top & lost),
        delta=round(100 * net / n, 3),
        interval=[round(100 * (net / n + sign * half), 3) for sign in (-1, 1)],
    )


def verify_trace(p):
    rec = read(p / "pair-trace.json")
    require(rec["source"] == digest(p / "joint-causes.json"), "Wrong interventions")
    table = read(p / "joint-causes.json")["votes"]
    truth = read(p / "joint-stock-reserve2.json")["truth"]
    indices = [i for i, t in enumerate(truth) if table["0"][i] != table["3"][i]]
    require([r["index"] for r in rec["cases"]] == indices, "Missing flips")
    losses = []
    for r in rec["cases"]:
        i = r["index"]
        v = [table[str(j)][i] for j in range(4)]
        require(
            v == r["votes"]
            and abs(sum(r["margin"]) - r["final"]) < 0.0005
            and r["final"] <= 0
            and r["margin"][0] >= 0,
            "Invalid margin decomposition",
        )
        require(
            all(
                0 <= j[0] < 2048 and len(j) == 6 and all(math.isfinite(x) for x in j)
                for j in [r["top_cross"], *r["channels"]]
            ),
            "Bad channel data",
        )
        if v[0] == truth[i]:
            losses.append(r)
    return losses


def trained(folder):
    p = folder / "transform"
    rec = read(p / "pair-policy.json")
    checked_weights(folder, rec["weights"])
    require(
        rec["parent"] == digest(p / "joint-policy.json")
        and rec["trace"] == digest(p / "pair-trace.json"),
        "Lineage mismatch",
    )
    trace = verify_trace(p)
    old = read(p / "joint-policy.json")
    require(set(rec["guard"]) == set(old["guard"]) | {"reserve2"}, "Missing panel")
    totals = 0
    archive = 0
    comparisons = {}
    for k, indices in rec["guard"].items():
        src = p / f"joint-stock-{k}.json"
        require(rec["sources"][k] == digest(src), "Earlier stock record changed")
        old_result = read(src)
        y = old_result["truth"]
        actual = read(p / f"pair-stock-{k}.json")
        require(
            actual["lock"] == digest(p / "pair-policy.json")
            and actual["items"] == read(p / "joint-preview.json")["panels"][k]["items"],
            "Different setting or panel",
        )
        new = actual["votes"]
        issued = old_result["actual"]
        candidates = list(issued.values())
        if k == "reserve2":
            candidates += list(read(p / "joint-causes.json")["votes"].values())
        must = [i for i, t in enumerate(y) if any(t == v[i] for v in candidates)]
        require(
            indices == must and set(old["guard"].get(k, [])) <= set(indices),
            "Incomplete protection",
        )
        require(all(new[i] == y[i] for i in indices), "Guard failure")
        totals += len(indices)
        comparisons[k] = paired(issued["joint"], new, y)
        if k != "reserve2":
            archive += len(indices)
            continue
        previous = paired(issued["cautious"], issued["joint"], y)
        benchmark = paired(issued["cautious"], new, y)
        require(all(new[r["index"]] == r["votes"][0] for r in trace), "Failed recovery")
    require(
        rec["margins"] == len(trace) == previous["lost"] and totals == rec["n"],
        "Wrong number of protected decisions",
    )
    local = read(p / "pair-local.json")
    require(local["trace"] == digest(p / "pair-trace.json"), "Rollback ledger drift")
    lookup = {q["index"]: q for q in local["groups"]}
    require(
        len(lookup) == len(local["groups"]) == sum(bool(q["reversal"]) for q in trace),
        "Missing reversal",
    )
    for j, g in enumerate(local["groups"]):
        for a in ("lost", "won"):
            require(
                g[a] == sum(v[a][j] for v in local["by_panel"].values()),
                "Incorrect group damage",
            )
        require(
            g["fixed"] == local["by_panel"]["reserve2"]["fixed"][j] and g["fixed"] >= 1,
            "Rollback mismatch",
        )
    for q in trace:
        if q["reversal"]:
            q["global"] = lookup[q["index"]]
            require(q["reversal"] == len(q["global"]["ids"]), "Different reversal")
    return {
        "trace": trace,
        "original": old["n"],
        "older": archive,
        "protected": totals,
        "comparison": comparisons,
        "previous": previous,
        "versus_cautious": benchmark,
        "linear_misses": sum(r["linear"] == r["votes"][0] for r in trace),
        "only": sum(len(set(r["votes"][:3])) == 1 for r in trace),
        "local": sum(bool(r["reversal"]) for r in trace),
        "calibration": [
            {a: b for a, b in r.items() if a != "rounds"} for r in rec["settings"]
        ],
        "step": rec["selected"],
        "relative": rec["relative"],
    }


def holdout(folder, k, full=True):
    p = folder / "transform"
    plan = read(p / "pair-plan.json")
    policy = read(p / "pair-policy.json")
    require(
        plan["policy"] == digest(p / "pair-policy.json")
        and plan["test"]["pblind"] == policy["holdout"]
        and plan["cal"] == policy["practice"]["pcal"],
        "Candidate or split drift",
    )
    require(sorted(plan["order"]) == list(range(2048)), "Group overlap")
    fp = p / f"pair-preview-{k}.json"
    record = read(fp)
    require(
        record["plan"] == digest(p / "pair-plan.json")
        and record["items"] == plan["test"][k],
        "Forecast drift",
    )
    seal = p / "pair-seal.json"
    require(
        all(
            digest(p / f"pair-preview-{name}.json") == lock
            for name, lock in read(seal).items()
        )
        and set(read(seal)) == set(plan["test"]),
        "Preview changed after lock",
    )
    replay = p / f"pair-replay-{k}.json"
    proof = read(replay)
    results = read(p / f"pair-grade-{k}.json")
    require(
        proof["seal"] == digest(seal) and results["replay"] == digest(replay),
        "Invalid grading order",
    )
    y = results["truth"]
    prob = record["belief"]
    require(
        len(prob) == len(y)
        and all(
            len(q) == 4
            and abs(sum(q) - 1) < 1.0e-7
            and min(q) >= 0
            and all(math.isfinite(v) for v in q)
            for q in prob
        ),
        "Invalid belief",
    )
    base = record["base"]
    joint = record["scans"][BOTH]["both"]
    repair = record["scans"][FIX]["both"]
    if full:
        for stage, expected in (("cautious", base), ("joint", joint), ("pair", repair)):
            path = p / (
                f"pair-stock-{k}.json"
                if stage == "pair"
                else f"pair-base-{stage}-{k}.json"
            )
            state = read(path)
            require(
                state["items"] == record["items"] and state["votes"] == expected,
                "Endpoint mismatch",
            )
            if stage == "pair":
                require(state["lock"] == plan["policy"], "Wrong stock checkpoint")
    grid = {}
    discrepancies = 0
    for name, row in record["scans"].items():
        actual = {col: v.copy() for col, v in row.items()}
        require(
            set(actual) == {"left", "right", "linear", "both"}
            and all(
                len(v) == len(y) and set(v) <= set(range(4)) for v in actual.values()
            ),
            "Bad scan",
        )
        for col, errors in proof["errors"][name].items():
            for i, value in errors:
                actual[col][i] = value
                discrepancies += 1
        grid[name] = compare(
            joint if name == FIX else base,
            row,
            actual,
            prob,
            y,
            plan["threshold"],
            plan["review"],
        )
    ranks = {}
    for family in ("s", "g"):
        pool = [(name, rec) for name, rec in grid.items() if name.startswith(family)]
        require(len(pool) == 16, "Missing pairs")

        def corr(key, target="pair", pool=pool):
            return rho([v[key] for _, v in pool], [v[target] for _, v in pool])

        ranks[family] = {
            "rho": corr("pred_pair"),
            "count_rho": corr("pair_flips"),
            "loss_rho": corr("pred", "lost"),
            "gain_rho": corr("pred_gain", "gained"),
            "predicted": max(pool, key=lambda q: q[1]["pred_pair"])[0],
            "observed": max(pool, key=lambda q: q[1]["pair"])[0],
        }
    after = read(p / f"pair-after-{k}.json")
    require(after["grade"] == digest(p / f"pair-grade-{k}.json"), "Trace after grading")
    trace = after["cases"]
    require(
        [r["index"] for r in trace]
        == [i for i, t in enumerate(y) if joint[i] == t != repair[i]],
        "Post-test losses missing",
    )
    scan = record["scans"][FIX]
    for r in trace:
        i = r["index"]
        require(
            r["votes"] == [joint[i], scan["left"][i], scan["right"][i], repair[i]]
            and abs(sum(r["margin"]) - r["final"]) < 0.0005,
            "Post-test intervention mismatch",
        )
        r["risk"] = prob[i][joint[i]]
        r["warn"] = r["risk"] >= plan["threshold"]
    require(sum(q["warn"] for q in trace) == grid[FIX]["hit"], "Warning counts changed")
    return {
        "trace": trace,
        "grid": grid,
        "errors": discrepancies,
        "ranks": ranks,
        "n": len(y),
        "against_cautious": paired(base, repair, y),
    }


def audit(folder):
    g = trained(folder)
    print(
        "Interaction guards",
        g["protected"],
        "prior",
        g["original"],
        "earlier joint",
        g["older"],
        "restored",
        len(g["trace"]),
        "missed by addition",
        g["linear_misses"],
    )
    for key in ("pblind", "publisher"):
        r = holdout(folder, key)
        print(key, "stock vs joint", r["grid"][FIX], "suffix errors", r["errors"])
        print("Ranking", r["ranks"])


def inspect(folder, index, panel="reserve2"):
    g = trained(folder) if panel == "reserve2" else holdout(folder, panel)
    for r in g["trace"]:
        if r["index"] == index:
            return {
                "labels": ["world", "sports", "business", "technology"],
                "choices": ["parent", "input only", "output only", "joint"],
                "components": [
                    "prior gap",
                    "input effect",
                    "output effect",
                    "interaction",
                ],
                "channels": [
                    "channel",
                    "old activation",
                    "new activation",
                    "input",
                    "output",
                    "interaction",
                ],
                "trace": r,
                "restored": r["votes"][0] if panel == "reserve2" else None,
            }
    raise ValueError(f"Choose a lost row, for example {g['trace'][0]['index']}")


def run(folder, download, t5, flan):
    from retention_audit import run as previous

    require(
        not folder.is_relative_to(ROOT / "evidence"), "Separate replay folder required"
    )
    previous(folder, download, t5, flan)
    args = []
    if t5:
        args += ["--t5", t5.resolve()]
    if flan:
        args += ["--flan", flan.resolve()]
    for script, last in (
        ("inputs", "joint-input-pblind"),
        ("transfer", "joint-input-publisher"),
        ("trace", "pair-trace"),
        ("fit", "pair-policy"),
        ("scan", "pair-preview-publisher"),
        ("verify", "pair-grade-publisher"),
        ("baselines", "pair-base-joint-publisher"),
        ("stock", "pair-stock-reserve2"),
        ("rollback", "pair-after-publisher"),
    ):
        if not (folder / f"transform/{last}.json").exists():
            call(
                "pair_" + script + ".py",
                folder,
                *args,
                *(["--download"] if download and script == "transfer" else []),
            )
    audit(folder)
