"""Functional regression diagnosis. Forced and shortened runs can only inform search."""

from wsp_q4_trace import read, sha, check
from live_rubric import reviewed
from wsp_chaintrace import split
import numpy as np
import json


def loadrun(path):
    end = read(path / "complete.json")
    check(
        end["log"] == sha(path / "engine.log")
        and end["rows"] == sha(path / "trials.jsonl"),
        "modified run",
    )
    data = [
        json.loads(line) for line in (path / "trials.jsonl").read_bytes().splitlines()
    ]
    check(len(data) == end.get("requests", end.get("count")), "request count")
    return data


def directions(deck, p, q):
    result = {}
    for k, item in deck.items():
        a, b = p[k], q[k]
        win = reviewed(item, a)
        if a["ok"] is None or b["ok"] is None or win == reviewed(item, b):
            continue
        t = split(a["ids"], b["ids"])
        check(t != None and t < min(len(a["ids"]), len(b["ids"])), "no rival token")
        y, n = (a, b) if win else (b, a)
        result[k] = (t, (y["ids"][t], n["ids"][t]), win)
    return result


def causal(b, deck, p, q, left, right, ink):
    """Find the first observable difference and probe necessity and sufficiency locally."""
    cases = directions(deck, p, q)
    results = []
    for goodleft in (True, False):
        k = next((k for k, (t, w, win) in cases.items() if win == goodleft), None)
        if k is None:
            continue
        t, watch, _ = cases[k]
        base, bad = (left, right) if goodleft else (right, left)
        good, failed = (p[k], q[k]) if goodleft else (q[k], p[k])
        item = deck[k]

        def probe(weights, mode, **kw):
            return b.run(
                item,
                weights,
                mode,
                watch=watch,
                limit=112 if item["kind"] == "function" else 48,
                **kw,
            )

        a, src = probe(base, "trace.correct", tap=t)
        z, dst = probe(bad, "trace.missed", tap=t)
        check(
            a["ids"] == good["ids"]
            and z["ids"] == failed["ids"]
            and list(src) == list(dst),
            "trace changed answer",
        )
        steps = list(src)
        diff = [
            float(
                np.linalg.norm(src[i] - dst[i])
                / max(1e-9, float(np.linalg.norm(src[i])))
            )
            for i in steps
        ]
        first = next((i for i, v in enumerate(diff) if v > 0), None)

        def evidence(row):
            score = row["scores"][t]["watched"]
            return dict(
                answer=row["answer"],
                id=row["ids"][t],
                margin=score[0] - score[1],
                correct=reviewed(item, row),
            )

        forced = probe(bad, "force", inject=(t, watch[0]))[0]
        broken = probe(base, "break", inject=(t, watch[1]))[0]
        indices = set([len(steps) - 1])
        if first is not None:
            indices.update(range(first, len(steps), max(1, (len(steps) - first) // 7)))
            indices.update(
                sorted(
                    range(first, len(steps)),
                    key=lambda i: diff[i] - diff[i - 1],
                    reverse=True,
                )[:3]
            )
        tests = []
        for i in sorted(indices):
            key = steps[i]
            v = probe(bad, "restore", tap=t, restore=(key, src[key]))[0]
            tests.append(dict(position=i, stage=key, **evidence(v)))
        results.append(
            dict(
                id=k,
                correct_parent=goodleft,
                step=t,
                watch=watch,
                first=first,
                relative_l2=diff,
                keys=steps,
                correct=evidence(a),
                failed=evidence(z),
                restored=tests,
                forced=evidence(forced),
                broken=evidence(broken),
            )
        )
        print(
            "causal",
            k,
            t,
            first,
            len(tests),
            sum(x["correct"] for x in tests),
            flush=True,
        )
    return results


def repeated(item, first, second):
    check(
        first["id"] == second["id"] == item["id"]
        and first["prompt_ids"] == second["prompt_ids"]
        and first["free"]
        and second["free"],
        "unmatched repetition",
    )
    if first["ids"] == second["ids"] and first["stop"] == second["stop"]:
        return True
    return first["stop"] == second["stop"] == "stop" and all(
        reviewed(item, r) for r in (first, second)
    )


def confirm(b, deck, specs, tag):
    cache = {}
    for i, order in enumerate((list(deck), list(reversed(deck)))):
        for j, k in enumerate(order):
            if j % 20 == 0:
                print(tag, i, j, len(deck), flush=True)
            for name in (
                list(specs) if (i + list(deck).index(k)) % 2 == 0 else list(specs)[::-1]
            ):
                r = b.run(deck[k], specs[name], tag + "." + name + "." + str(i))[0]
                check(r["free"], "not free")
                key = k, name
                if i:
                    check(
                        repeated(deck[k], cache[key], r),
                        "repeat drift " + k,
                    )
                else:
                    cache[key] = r
    return {
        n: sum(reviewed(deck[k], r) for (k, m), r in cache.items() if m == n)
        for n in specs
    }
