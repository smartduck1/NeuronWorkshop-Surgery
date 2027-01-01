"""Search outside a conflicting edit set with recombined weight groups. No case-level routing."""

from pathlib import Path
import sys
from wsp_q4_trace import Bench, ORIGIN, recipe, read, save, sha, check
from wsp_intervene import toggle, same
from wsp_follow import pairs
from wsp_math_review import reviewed
from wsp_chaintrace import split


def proposals(plan, lattice):
    full = plan["mask"]
    # Anchor the full winner and the largest sub-edit retaining all but the hardest loss.
    # Prefer the latter if there are several compatible anchors of equal size.
    by_loss = sorted(
        plan["losses"],
        key=lambda k: lattice["causes"][k]["failed_subsets"],
        reverse=True,
    )
    valid = [
        m
        for m, v in lattice["outcomes"].items()
        if all(v["results"][k]["ok"] for k in by_loss[1:])
    ]
    anchors = [full, max(valid, key=lambda m: (m.count("1"), m))]
    queue = []
    for j, v in enumerate(full):
        if v == "1":
            continue
        for mask in anchors:
            q = toggle(mask, j)
            if q not in queue:
                queue.append(q)
    return by_loss, anchors, queue


def execute(previous, follow, dest):
    deck, left, right = pairs(previous)
    info = read(follow / "plan.json")
    result = read(follow / "complete.json")
    check(
        sha(follow / "subsets.json") == result["subsets"]
        and result["chosen"] is None
        and info["source"] == sha(previous / "summary.json"),
        "need a completed conflict analysis",
    )
    sub = read(follow / "subsets.json")
    loss, anchors, queue = proposals(info, sub)
    keys = loss + info["gains"] + info["kept"]
    check(
        len(keys) == len(set(keys))
        and set(keys)
        == {
            k for k in deck if reviewed(deck[k], left[k]) or reviewed(deck[k], right[k])
        },
        "incomplete objectives",
    )
    dest.mkdir(exist_ok=False)
    save(
        dest / "plan.json",
        dict(
            anchors=anchors,
            queue=queue,
            order=keys,
            prior=sha(follow / "complete.json"),
            controls=info["new"],
        ),
    )
    print(
        "queue",
        len(queue),
        "anchors",
        [recipe(m) for m in anchors],
        "required",
        len(keys),
        flush=True,
    )
    winner = None
    table = {}
    cache = {}
    with Bench(dest / "engine") as b:
        for k in loss + info["gains"]:
            for m, v in [(ORIGIN, left[k]), (info["mask"], right[k])]:
                u, _ = b.run(deck[k], m, "anchor_check")
                same(u, v)
        for i, m in enumerate(queue):
            tests = {}
            for k in keys:
                a = left[k]
                c = right[k]
                t = split(a["ids"], c["ids"])
                if t is not None and t < min(len(a["ids"]), len(c["ids"])):
                    watch = (a["ids"][t], c["ids"][t])
                else:
                    t = None
                    watch = (0, 1)
                row, _ = b.run(deck[k], m, "compensate", watch=watch)
                ok = reviewed(deck[k], row)
                gap = None
                if (
                    t is not None
                    and len(row["ids"]) > t
                    and row["ids"][:t] == a["ids"][:t]
                ):
                    x, y = row["scores"][t]["watched"]
                    gap = (x - y) * (1 if reviewed(deck[k], a) else -1)
                tests[k] = dict(ok=ok, answer=row["answer"], ids=row["ids"], margin=gap)
                if not ok:
                    break
            table[m] = dict(
                recipe=recipe(m),
                tests=tests,
                first_failed=next((q for q, r in tests.items() if not r["ok"]), None),
            )
            if len(tests) == len(keys) and all(x["ok"] for x in tests.values()):
                winner = m
                break
            if (i + 1) % 8 == 0:
                print(
                    "examined",
                    i + 1,
                    "best guard prefix",
                    max(
                        sum(q["ok"] for q in v["tests"].values())
                        for v in table.values()
                    ),
                    flush=True,
                )
        save(dest / "search.json", dict(tested=table, winner=winner))
        if winner:
            for k in reversed(loss + info["gains"]):
                r, _ = b.run(deck[k], winner, "repeat")
                check(r["ids"] == table[winner]["tests"][k]["ids"], "unstable transfer")
            for k in deck:
                if k not in keys:
                    b.run(deck[k], winner, "remaining")
            for k, item in info["new"].items():
                cache[k] = []
                for m in (ORIGIN, winner):
                    r, _ = b.run(item, m, "transfer")
                    cache[k].append(dict(ok=reviewed(item, r), answer=r["answer"]))
            save(dest / "transfer.json", cache)
    save(
        dest / "complete.json",
        dict(
            winner=winner,
            evidence=sha(dest / "engine/complete.json"),
            search=sha(dest / "search.json"),
        ),
    )
    print("tested", len(table), "survivor", recipe(winner) if winner else "none")


if __name__ == "__main__":
    execute(*(Path(v) for v in sys.argv[1:]))
