"""Reversible token, residual and weight interventions. Every score used as a win is free-running."""

from pathlib import Path
import sys
import numpy as np
from wsp_q4_trace import (
    Bench,
    FOCUS,
    ORIGIN,
    TRIAL,
    LABELS,
    check,
    cases,
    initial,
    save,
    recipe,
)
from wsp_chaintrace import split


def gap(row, k):
    a, b = row["scores"][k]["watched"]
    return a - b


def same(a, b):
    check(
        a["prompt_ids"] == b["prompt_ids"]
        and a["ids"] == b["ids"]
        and a["stop"] == b["stop"]
        and a["ok"] == b["ok"],
        "unstable control " + a["id"],
    )


def checked(a, r, k, wa):
    check(
        r["prompt_ids"] == a["prompt_ids"]
        and r["ids"][:k] == a["ids"][:k]
        and len(r["ids"]) > k
        and r["watch"] == wa,
        "changed comparison prefix",
    )


def toggle(mask, j):
    return mask[:j] + str(1 - int(mask[j])) + mask[j + 1 :]


def brief(row):
    return {k: row[k] for k in ("answer", "stop", "ids", "ok", "free", "reason")}


def describe(bench, deck, key, records, deep=True, trial=TRIAL):
    a, b = records
    k = split(a["ids"], b["ids"])
    if k is None or k == min(len(a["ids"]), len(b["ids"])) or a["ok"] == b["ok"]:
        return None
    item = deck[key]
    watch = a["ids"][k], b["ids"][k]
    # Confirm unperturbed outcomes on the same prefix, including when memory is copied for inspection.
    right, rb = bench.run(item, trial, "capture", watch=watch, tap=k)
    left, ra = bench.run(item, ORIGIN, "capture", watch=watch, tap=k)
    for u, v in [(a, left), (b, right)]:
        same(u, v)
    results = dict(
        id=key,
        slot=k,
        watch=list(watch),
        goal=watch[0 if a["ok"] else 1],
        before=brief(left),
        after=brief(right),
        before_gap=gap(left, k),
        after_gap=gap(right, k),
        tokens=[bench.tok.id_to_token(t) for t in watch],
        layers=[],
        forced=[],
    )
    for i, src in enumerate((left, right)):
        dst = (right, left)[i]
        forced, _ = bench.run(
            item, src["mask"], "inject_once", watch=watch, inject=(k, watch[1 - i])
        )
        checked(src, forced, k, watch)
        check(
            forced["scores"][k]["preferred"] == watch[i]
            and forced["ids"][k] == watch[1 - i],
            "wrong force",
        )
        results["forced"].append(
            dict(
                **brief(forced),
                base=["before", "after"][i],
                identical_to_donor=forced["ids"] == dst["ids"]
                and forced["stop"] == dst["stop"],
            )
        )
    if deep:
        results["prefix_flow"] = []
        # Feedback can enter low layers on the next step even when the emitted prefix is identical.
        for t in range(k + 1):
            if t == k:
                origin, modified, one, two = left, right, ra, rb
            else:
                origin, one = bench.run(
                    item, ORIGIN, "prefix_left", watch=watch, tap=t, limit=t + 1
                )
                modified, two = bench.run(
                    item, trial, "prefix_right", watch=watch, tap=t, limit=t + 1
                )
                check(
                    origin["ids"][: t + 1]
                    == modified["ids"][: t + 1]
                    == left["ids"][: t + 1],
                    "earlier fork",
                )
            repeat, control = bench.run(
                item, ORIGIN, "null_replay", watch=watch, tap=t, limit=t + 1
            )
            check(
                repeat["ids"][: t + 1] == origin["ids"][: t + 1], "control instability"
            )

            def relative(x, y):
                return float(
                    np.linalg.norm(x.astype(float) - y)
                    / max(np.linalg.norm(x.astype(float)), 1e-9)
                )

            diff = [
                dict(point=l, change=relative(x, two[l]), noise=relative(x, control[l]))
                for l, x in one.items()
            ]
            observed = next(
                (d["point"] for d in diff if d["change"] > max(5 * d["noise"], 1e-7)),
                None,
            )
            flow = dict(
                step=t,
                first_observed=observed,
                max_noise=max(d["noise"] for d in diff),
                trace=diff,
            )
            if t < k:
                point = (0, 39, 1)
                res, _ = bench.run(
                    item,
                    trial,
                    "restore_prior_step",
                    watch=watch,
                    tap=t,
                    restore=(point, one[point]),
                )
                flow["prior_restore"] = dict(
                    **brief(res),
                    same_prefix=res["ids"][:k] == left["ids"][:k],
                    gap=gap(res, k)
                    if len(res["ids"]) > k and res["ids"][:k] == left["ids"][:k]
                    else None,
                )
            results["prefix_flow"].append(flow)
        for l, x in ra.items():
            y = rb[l]
            v = np.linalg.norm(x.astype(float) - y) / max(
                np.linalg.norm(x.astype(float)), 1e-9
            )
            event = dict(pass_index=l[0], layer=l[1], stage=l[2], relative=float(v))
            if v > 0 and l[1] >= 28 and (l[2] == 1 or trial[(l[1] - 28) * 3] == "1"):
                test, _ = bench.run(
                    item,
                    trial,
                    "restore_hidden",
                    watch=watch,
                    restore=(l, x),
                    tap=k,
                    limit=k + 1,
                )
                checked(left, test, k, watch)
                event.update(gap=gap(test, k), next=test["ids"][k])
                if test["ids"][k] == watch[0] and "first_rescue" not in results:
                    full, _ = bench.run(
                        item,
                        trial,
                        "restore_decode",
                        watch=watch,
                        restore=(l, x),
                        tap=k,
                    )
                    checked(left, full, k, watch)
                    check(full["ids"][k] == test["ids"][k], "non-repeatable rescue")
                    results["first_rescue"] = dict(loc=l, **brief(full))
            results["layers"].append(event)
        results["earlier_change"] = any(
            p["relative"] for p in results["layers"] if p["layer"] < 28
        )
        results["clean_null"] = all(d["max_noise"] == 0 for d in results["prefix_flow"])
        check(any(p["relative"] for p in results["layers"]), "no activation difference")
    print(
        "fork",
        key,
        k,
        watch,
        "gap",
        round(gap(left, k), 4),
        round(gap(right, k), 4),
        "forced",
        [x["answer"][:30] for x in results["forced"]],
        results.get("first_rescue", {}).get("loc"),
        flush=True,
    )
    save(bench.path / ("fork-" + key + ".json"), results)
    return results


def sweep(bench, deck, pairs, forks):
    active = [j for j, n in enumerate(TRIAL) if n == "1"]
    labels = list(forks)
    check(labels, "no paired, graded split")
    design = []

    def evaluate(mask):
        v = []
        picks = []
        cost = 0
        for key, f in forks.items():
            k = f["slot"]
            watch = tuple(f["watch"])
            sign = 1 if f["goal"] == watch[0] else -1
            u, _ = bench.run(deck[key], mask, "weight_probe", watch=watch, limit=k + 1)
            usable = u["ids"][:k] == pairs[key][0]["ids"][:k] and len(u["ids"]) > k
            v.append(sign * gap(u, k) if usable else None)
            picks.append(u["ids"][k] if usable else None)
            cost += int(not usable or picks[-1] != f["goal"])
        design.append(dict(mask=mask, margins=v, choices=picks, misses=cost))
        print(
            "screen",
            recipe(mask),
            cost,
            [None if x is None else round(x, 3) for x in v],
            flush=True,
        )

    for base in [ORIGIN, TRIAL]:
        evaluate(base)
        for j in active:
            evaluate(toggle(base, j))
    save(
        bench.path / "screen.json",
        dict(ids=labels, active=[LABELS[i] for i in active], rows=design),
    )
    # A local response surface is a proposal generator. Only re-decoded masks count.
    s = 1 + len(active)
    grid = (
        (np.arange(2 ** len(active))[:, None] >> np.arange(len(active))) & 1
    ).astype(float)
    margins = np.array([r["margins"] for r in design], dtype=float)
    base = margins[0]
    tip = margins[s]
    near = base + grid @ np.nan_to_num(margins[1:s] - base)
    far = tip + (1 - grid) @ np.nan_to_num(margins[s + 1 :] - tip)
    frac = grid.mean(1, keepdims=True)
    pred = (1 - frac) * near + frac * far
    den = np.maximum(1e-4, np.abs(tip - base))

    def mk(arr):
        m = ORIGIN
        for on, j in zip(arr, active):
            if on:
                m = toggle(m, j)
        return m

    queue = []

    def add(m):
        if m not in queue and m not in [TRIAL, ORIGIN]:
            queue.append(m)

    for r in design:
        if r["misses"] == 0:
            add(r["mask"])
    for family in (pred, near, far, np.minimum(near, far)):
        rank = sorted(
            range(len(grid)),
            key=lambda n: float(np.min(family[n] / den)) - 0.012 * grid[n].sum(),
            reverse=True,
        )
        for idx in rank[:3]:
            add(mk(grid[idx]))
    for r in sorted(design, key=lambda r: r["misses"]):
        add(r["mask"])
    for m in queue[:12]:
        if m not in [r["mask"] for r in design]:
            evaluate(m)

    def order(r):
        return (
            r["misses"],
            r["mask"].count("1"),
            -min(
                (v if v is not None else -999) / scale
                for v, scale in zip(r["margins"], den)
            ),
        )

    winners = []
    for r in sorted(design, key=order):
        if r["mask"] in (TRIAL, ORIGIN):
            continue
        wins = {}
        for key in pairs:
            u, _ = bench.run(deck[key], r["mask"], "decode_candidate")
            wins[key] = brief(u)
        win = dict(
            mask=r["mask"],
            recipe=recipe(r["mask"]),
            total=sum(v["ok"] for v in wins.values()),
            rows=wins,
        )
        print("decode", win["recipe"], win["total"], flush=True)
        winners.append(win)
        if len(winners) >= 5 or win["total"] == len(pairs):
            break
    winner = max(winners, key=lambda x: x["total"])
    save(
        bench.path / "search.json",
        dict(ids=labels, probes=design, decoded=winners, selected=winner["mask"]),
    )
    return winner


def exercise(path, deep=True):
    deck = cases()
    with Bench(path) as bench:
        pairs = initial(bench)
        # Run in reverse order here to surface order/state dependence.
        forks = {}
        for key in FOCUS:
            result = describe(bench, deck, key, pairs[key], deep)
            if result:
                forks[key] = result
        win = sweep(bench, deck, pairs, forks)
        for key in reversed(FOCUS):
            u, _ = bench.run(deck[key], win["mask"], "reverse_candidate")
            check(brief(u) == win["rows"][key], "reverse instability")


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
