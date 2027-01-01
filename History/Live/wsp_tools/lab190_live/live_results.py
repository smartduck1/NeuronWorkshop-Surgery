"""Offline result verification. Code checks use a restricted interpreter and never use eval or exec."""

from pathlib import Path
import json, gzip, hashlib
from wsp_live_surgery import paired, checked, trace, digest, compare, need
from wsp_live_surgery import prefix_leads
from live_rubric import grade, review, earlier_proof, proof, full_clock

MODES = ("base", "donor", "proposal")


def mark(item, answer, stop):
    if item["kind"] == "function":
        from code_checks import assessment

        return assessment(item, answer, stop)
    ok, why = review(item, answer, stop)
    clock = full_clock(item, answer, stop)
    evidence = earlier_proof(item, answer, stop) or proof(item, answer, stop)
    return dict(
        ok=bool(ok or evidence or clock),
        recorded=bool(ok or evidence),
        reason=evidence or clock or why,
        strict=bool(grade(item, answer, stop)[0]),
    )


def packrow(r, item, tok, tokenizer, context):
    need(
        r["free"]
        and r["force"][0] < 0
        and r["layer"] is None
        and r["limit"]
        == r.get("requested", r["limit"])
        == (112 if item["kind"] == "function" else 48),
        "diagnostics excluded",
    )
    need(r["id"] == item["id"], "row ID")
    marks = mark(item, r["answer"], r["stop"])
    need(
        marks["strict"] == r["strict"]
        and (
            marks["ok"] == r["ok"]
            if item["kind"] == "function"
            else marks["recorded"] == r["ok"] or proof(item, r["answer"], r["stop"])
        ),
        "grader mismatch",
    )
    fields = "id ids prompt_ids answer stop free scores limit force layer".split()
    data = {k: r[k] for k in fields}
    need(
        tok.decode(r["ids"], skip_special_tokens=True).strip() == r["answer"],
        "decoder drift",
    )
    return dict(
        data,
        pieces=[tok.id_to_token(i) for i in r["ids"]],
        tokenizer=tokenizer,
        context=context,
        rubric=digest(["reviewed-clock-190", item]),
        **marks,
    )


def panel(deck, groups):
    need(list(groups) == list(MODES) or set(groups) == set(MODES), "missing profile")
    if any(v["kind"] == "function" for v in deck.values()):
        from code_checks import live_grade

        def annotated(r):
            item = deck[r["id"]]
            if item["kind"] != "function":
                return r
            result = live_grade(item, r["answer"], r["stop"])
            need(
                result["ok"] == r["ok"]
                and r.get("checks", result["checks"]) == result["checks"],
                "input score drift",
            )
            return dict(r, **result)

        groups = {
            k: [[annotated(r) for r in rows] for rows in passes]
            for k, passes in groups.items()
        }
    need(
        len(deck) == len({r["prompt"].strip() for r in deck.values()}),
        "duplicate prompt",
    )
    for profile, passes in groups.items():
        for rows in passes:
            need(checked(rows).keys() == deck.keys(), "different coverage")
            for r in rows:
                item = deck[r["id"]]
                need(
                    item["id"] == r["id"]
                    and r["rubric"] == digest(["reviewed-clock-190", item]),
                    "case changed",
                )
                need(
                    r["limit"] == (112 if item["kind"] == "function" else 48)
                    and r.get("ids")
                    and len(r["ids"]) <= r["limit"],
                    "budget",
                )
                need(
                    all(
                        r[k] == v for k, v in mark(item, r["answer"], r["stop"]).items()
                    ),
                    "unverified grade",
                )
    a, b, c = [groups[k] for k in MODES]
    result = paired(a, c, [b])
    original = paired(a, b)
    rows = [checked(g[0]) for g in (a, b, c)]

    def ok(i):
        return {k for k in deck if rows[i][k]["ok"]}

    before, after, last = map(ok, range(3))
    transitions = []
    for k, case in deck.items():
        x, y, z = [g[k] for g in rows]

        def fork(l, r):
            d = compare(l, r)
            return {
                key: d[key]
                for key in ("first", "state", "verdict", "left", "right", "rewritten")
            }

        transitions.append(
            dict(
                id=k,
                group=case["group"],
                prompt=case["prompt"],
                expected=case["expected"],
                results=[
                    {
                        k: v[k]
                        for k in (
                            "answer",
                            "ok",
                            "reason",
                            "strict",
                            "stop",
                            "ids",
                            "pieces",
                        )
                    }
                    for v in (x, y, z)
                ],
                original=fork(x, y),
                caution=prefix_leads(x, z),
                change=fork(x, z),
                repair=fork(y, z),
            )
        )
        if case["kind"] == "function":
            from code_checks import input_trace

            transitions[-1]["inputs"] = input_trace(case, (x, y, z))
    # The history is explicitly an evaluation order. Physical donor/base inputs are listed separately.
    chain = trace(
        [
            dict(name=name, parent=MODES[i - 1] if i else None, rows=groups[name][0])
            for i, name in enumerate(MODES)
        ]
    )
    need(set(chain[-1]["missing"]) == set(result["missing"]), "retention mismatch")
    progress = dict(
        count=len(deck),
        limit=next(iter(rows[0].values()))["limit"],
        scores=list(map(len, (before, after, last))),
        strict=[sum(z["strict"] for z in v.values()) for v in rows],
        recorded=[sum(z["recorded"] for z in v.values()) for v in rows],
        known=len(before | after),
        retained=len(last & (before | after)),
        old_lost=sorted(
            k
            for k in before
            if rows[2][k]["ok"] is False and rows[2][k]["stop"] == "stop"
        ),
        new_gains=sorted(
            k
            for k in last
            if rows[0][k]["ok"] is False and rows[0][k]["stop"] == "stop"
        ),
        donor_gains=sorted(
            k
            for k in after
            if rows[0][k]["ok"] is False and rows[0][k]["stop"] == "stop"
        ),
        donor_lost=sorted(
            k
            for k in before
            if rows[1][k]["ok"] is False and rows[1][k]["stop"] == "stop"
        ),
        kept_gains=sorted(
            k
            for k in after & last
            if rows[0][k]["ok"] is False and rows[0][k]["stop"] == "stop"
        ),
        restored=sorted(
            k
            for k in before & last
            if rows[1][k]["ok"] is False and rows[1][k]["stop"] == "stop"
        ),
        extras=sorted(
            k
            for k in last
            if all(g[k]["ok"] is False and g[k]["stop"] == "stop" for g in rows[:2])
        ),
        lost_union=result["missing"],
        pending=result["pending"],
        input_losses=result["input_losses"],
        input_gains=result["input_gains"],
        eligible=result["eligible"],
        passes=result["passes"],
        repeat_rewrites=result["repeat_rewrites"],
        strict_rewrites=result["rewritten"],
        equivalent=[
            sorted(k for k, r in v.items() if r["ok"] and not r["strict"]) for v in rows
        ],
        token_changes=len(result["forks"]),
        donor_changes=len(original["forks"]),
        signature=result["evidence"],
    )
    return dict(summary=progress, rows=transitions, trace=chain)


def audit(blob):
    need(blob["model"] in ("inkling", "qwen") and blob["version"] == 1, "wrong schema")
    reports = {}
    prompts = set()
    ids = set()
    for section, b in blob["panels"].items():
        deck = b["cases"]
        if any(v["kind"] == "function" for v in deck.values()):
            from code_checks import tasks

            known = tasks(blob["source"]["seed"], "both")
            need(
                all(
                    k in known and digest(v) == digest(known[k])
                    for k, v in deck.items()
                ),
                "unverified function oracle",
            )
        need(not set(deck) & ids, "reused ID")
        ids.update(deck)
        unique = {v["prompt"].strip() for v in deck.values()}
        need(not prompts & unique, "overlapping panels")
        prompts.update(unique)
        reports[section] = panel(deck, b["groups"])
    need(reports, "no panels")
    if "pinpoint" in blob["source"]:
        from pinpoint import verify_probe

        verify_probe(blob)
    if "length_followup" in blob["source"]:
        from pinpoint import fetch

        record = blob["source"]["length_followup"]
        seen = {}
        for v in record["results"]:
            item, parents = fetch(blob, v["id"])
            a = parents[v["profile"]]
            need(
                a["limit"] < record["budget"] <= 256
                and v["n"] == len(v["ids"]) <= record["budget"]
                and v["ids"][: len(a["ids"])] == a["ids"],
                "unmatched extended run",
            )
            if a["stop"] == "stop":
                need(
                    v["ids"] == a["ids"] and v["stop"] == a["stop"],
                    "altered complete run",
                )
            need(
                all(v[k] == x for k, x in mark(item, v["answer"], v["stop"]).items()),
                "extended regrade mismatch",
            )
            history = seen.setdefault((v["id"], v["profile"]), [])
            need(
                v["run"] == len(history)
                and v["same_prefix"]
                and v["same_repeat"]
                and (not history or (v["ids"], v["stop"], v["answer"]) == history[0]),
                "repeat drift",
            )
            history.append((v["ids"], v["stop"], v["answer"]))
        need(
            seen
            and all(len(seen.get((k, m), [])) == 2 for k, _ in seen for m in MODES),
            "missing repeat",
        )
    summaries = [x["summary"] for x in reports.values()]
    allclear = all(
        not r["pending"] and not r["lost_union"] and not r["input_losses"]
        for r in summaries
    )
    return dict(
        model=blob["model"],
        reports=reports,
        status="passes measured panel"
        if allclear and any(r["new_gains"] for r in summaries)
        else "hold",
        evidence=digest(blob),
        causes=blob.get("causes", []),
        source=blob["source"],
    )


def write_evidence(path, data):
    result = audit(data)
    raw = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    with Path(path).open("xb") as f:
        f.write(gzip.compress(raw, 5, mtime=0))
    return result


def verify_evidence(path, expected=None):
    raw = Path(path).read_bytes()
    if expected:
        need(
            hashlib.sha256(raw).hexdigest() == expected, "evidence fingerprint mismatch"
        )
    return audit(json.loads(gzip.decompress(raw)))


def show(result):
    print(result["model"], result["status"])
    for label, doc in result["reports"].items():
        h = doc["summary"]
        print(
            f"{label}  n={h['count']}  passes={h['passes']}  base/donor/proposal={h['scores']}  protected={h['retained']}/{h['known']}"
        )
        print(
            "  base losses",
            h["old_lost"],
            "  gained",
            h["new_gains"],
            "  missing from either",
            h["lost_union"],
            "  review",
            h["pending"],
        )
