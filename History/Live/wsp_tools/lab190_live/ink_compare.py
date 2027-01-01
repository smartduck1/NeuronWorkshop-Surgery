"""Freeze enrollment by distinct input, then measure both actual checkpoint endpoints before repair."""

from pathlib import Path
import sys
from ink_native import InkSession, base, edit
from wsp_q4_trace import cases, check, save, sha
from wsp_chaintrace import split
from repair import repeated


def unique(items):
    result = {}
    seen = {}
    for item in items:
        key = item["id"]
        text = item["prompt"]
        if text in seen:
            check(item["expected"] == seen[text]["expected"], "incompatible duplicate")
            continue
        check(key not in result, "id collision")
        result[key] = item
        seen[text] = item
    return result


def cohort():
    return unique([*cases("clock").values(), *cases("direct").values()])


def run(dest):
    deck = cohort()
    reserve = cases("hard")
    check(
        not set(x["prompt"] for x in deck.values())
        & set(x["prompt"] for x in reserve.values()),
        "overlap",
    )
    dest.mkdir(exist_ok=False)
    save(dest / "plan.json", dict(deck=deck, reserve=reserve))
    pairs = {}
    flips = []
    with InkSession(dest / "run") as b:
        for i, (k, item) in enumerate(deck.items()):
            pair = [
                b.run(item, s, "parent")[0]
                for s in ((base, edit) if i % 2 == 0 else (edit, base))
            ]
            if i % 2:
                pair.reverse()
            a, z = pairs[k] = pair
            if a["ok"] != z["ok"]:
                flips.append(k)
            if i % 12 == 0 or a["ok"] != z["ok"]:
                print(
                    i, k, a["answer"][:26], z["answer"][:26], a["done"][:35], flush=True
                )
        results = dict(
            n=len(deck),
            before=sum(a["ok"] for a, z in pairs.values()),
            after=sum(z["ok"] for a, z in pairs.values()),
            flips=flips,
        )
        print(results, flush=True)
        for k in reversed(deck):
            a, z = pairs[k]
            t = split(a["ids"], z["ids"])
            for j, s in [(1, edit), (0, base)]:
                row, snap = b.run(
                    deck[k],
                    s,
                    "repeat",
                    tap=t
                    if k in flips
                    and t is not None
                    and t < min(len(a["ids"]), len(z["ids"]))
                    else -1,
                )
                check(
                    repeated(deck[k], pairs[k][j], row),
                    "repeat drift " + k,
                )
    save(
        dest / "summary.json", dict(**results, receipt=sha(dest / "run/complete.json"))
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
