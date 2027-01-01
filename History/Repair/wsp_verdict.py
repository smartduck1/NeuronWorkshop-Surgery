"""Replay order-locked native trials. Separate exact correctness, rewrites, drift and regression."""

import argparse
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from wsp_deck import sha, write

PLAN = "15e0a6df7a8de35f6d9547e3d85d5e3223876873f2a06eb15b02ff43bbe7446e"
REFERENCE = "4538084aaf177e93d7c34c3a925503c9b10c1d91991415156fde9a36fb63f190"
REPLICA = "b9e27c0041decd019499b2d2b59c44a4298c3012e8ac7111ebfa02d314f363bf"
DRIVER = "529af0775a359a7e8114d8fd01c8956aa635382cb034486e4b7403e827c46054"
RUN_FILES = {"config": "config.json", "raw": "raw.jsonl", "log": "engine.log"}


def read(path):
    return json.loads(path.read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unwrap(raw):
    s = unicodedata.normalize("NFC", raw).strip().replace("−", "-")
    for pat in [
        r"\x60{3}(?:json|text|python)?\s*([\s\S]*?)\s*\x60{3}",
        r"\*\*([^*]+)\*\*",
        r"\x60([^\x60]+)\x60",
        r"\$([^$]+)\$",
        r"\\\[\s*([\s\S]+?)\s*\\\]",
        r"\\\(\s*([\s\S]+?)\s*\\\)",
        r"\\boxed\{([^{}]+)\}",
    ]:
        m = re.fullmatch(pat, s, flags=re.I)
        if m:
            s = m[1].strip()
    return s


def grade(case, answer, stop="stop"):
    """Never execute a prediction. Accept whole values only, never substrings or unfinished answers."""
    if stop != "stop":
        return False, "incomplete"
    s = unwrap(answer)
    target = case["expected"]
    kind = case["kind"]
    if kind == "array":
        try:
            seq = json.loads(s)
        except (ValueError, RecursionError):
            return False, "format"
        if type(seq) is not list or not all(type(x) is int for x in seq):
            return False, "format"
        ok = seq == target
    elif kind in ["int", "decimal"]:
        field = re.fullmatch(
            r'\{\s*"(?:answer|content|result)"\s*:\s*("[+-]?[0-9.]+"|[+-]?[0-9.]+)\s*\}', s
        )
        if field:
            s = field[1].strip('"')
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", s):
            return False, "format"
        ok = Decimal(s) == Decimal(str(target))
    elif kind == "word":
        s = s.removesuffix(".").strip()
        if len(s) > 1 and s[0] in "\"'" and s[-1] == s[0]:
            s = s[1:-1]
        if not s.isalpha():
            return False, "format"
        ok = s.casefold() == target.casefold()
    else:
        raise ValueError(kind)
    return ok, ("correct" if ok else "wrong")


def deck_data(path):
    require(
        sha(path / "plan.json") == PLAN and sha(path / "reference.json") == REFERENCE,
        "unexpected plan or reference",
    )
    plan = read(path / "plan.json")
    ref = read(path / "reference.json")
    runtime = path / "runtime.json"
    if runtime.exists():
        require(sha(runtime) == REPLICA, "unregistered replica")
        engines = read(runtime)["engines"]
        for arm,cfg in ref.items():
            cfg["engine"] = engines[arm[0]]
    for k, v in plan["orders"].items():
        require(sha(path / (k + ".json")) == v, "changed deck")
    cases = read(path / "a.json")
    ids = [c["id"] for c in cases]
    require(len(ids) == len(set(ids)) and cases[::-1] == read(path / "b.json"), "order mismatch")
    core = {x["id"]: x for x in cases if x["split"] != "echo"}
    for x in cases:
        if x["split"] == "echo":
            require(
                x == dict(core[x["copy_of"]], id=x["id"], copy_of=x["copy_of"], split="echo"),
                "broken echo",
            )
    return plan, ref, cases


def batch(path, expected, order, check_hooks=True):
    receipt = read(path / "receipt.json")
    require(receipt == {k: sha(path / v) for k, v in RUN_FILES.items()}, f"broken receipt {path}")
    cfg = read(path / "config.json")
    require(cfg == expected, f"configuration drift {path}")
    if check_hooks:
        logs = (path / "engine.log").read_bytes().decode("utf8", "replace")
        isq = cfg["family"].startswith("Qwen")
        hook = "Mid-Core ONLINE" if isq else "Mid-Loop ONLINE"
        learned = any("learned_wm" in name for name in cfg["weights"])
        wm = re.findall(r"WhiteMatter\([^)]*\)=ONLINE(\(LEARNED\))?", logs)
        require(
            wm == ["(LEARNED)" if learned else ""]
            and hook in logs
            and (not isq or "loop T=2" in logs),
            f"hook mismatch {path}",
        )
    raw = [json.loads(s) for s in (path / "raw.jsonl").read_bytes().splitlines()]
    require(
        [r["id"] for r in raw] == [c["id"] for c in order],
        f"missing, reordered or duplicate answers in {path}",
    )
    results = {}
    for c, r in zip(order, raw):
        end = r["done"].split()
        ids = r["ids"]
        require(
            len(end) >= 6
            and end[0] == "DONE"
            and int(end[1]) == len(ids) <= cfg["max_new"]
            and end[5] in ("stop", "length")
            and all(type(n) is int and n >= 0 for n in ids),
            "token receipt",
        )
        require(math.isfinite(r["seconds"]) and r["seconds"] > 0, "timing")
        ok, why = grade(c, r["answer"], end[5])
        results[c["id"]] = dict(
            answer=r["answer"], ok=int(ok), status=why, seconds=r["seconds"], tokens=len(ids)
        )
    return results


def load_family(family, trials, deck):
    plan, ref, rows = deck
    record = read(trials / (family + ".json"))
    bases = {k: v for k, v in plan["bases"].items() if k.startswith(plan["families"][family])}
    require(
        record == dict(plan=PLAN, bases=bases, driver=DRIVER, order=plan["run_order"]),
        "wrong engine driver, plan or base",
    )
    runs = {}
    for t in plan["run_order"]:
        order = plan["schedule"][t[1]]
        expect = dict(ref[family + t[0]], suite=plan["orders"][order])
        runs[t] = batch(trials / (family + t), expect, rows if order == "a" else rows[::-1])
    return runs


def sign(pos, neg):
    n = pos + neg
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)


def holm(p):
    result = {}
    prev = 0.0
    for i, key in enumerate(sorted(p, key=p.get)):
        result[key] = prev = max(prev, min(1.0, (len(p) - i) * p[key]))
    return result


def classify(x, y):
    if min(x) != max(x) or min(y) != max(y):
        return "unstable"
    return {(0, 1): "fixed", (1, 0): "lost", (1, 1): "both correct", (0, 0): "both wrong"}[
        x[0], y[0]
    ]


def paired(a, b):
    return dict(
        fixes=sum(x == 0 and y == 1 for x, y in zip(a, b, strict=True)),
        losses=sum(x == 1 and y == 0 for x, y in zip(a, b, strict=True)),
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    diffs = {k: statistics.mean(r["lower"] for r in v) for k, v in groups.items()}
    upper = statistics.mean(statistics.mean(r["upper"] for r in v) for v in groups.values())
    pos = sum(x > 0 for x in diffs.values())
    neg = sum(x < 0 for x in diffs.values())
    byarm = [[r[arm] for r in rows] for arm in ("before", "after")]
    return dict(
        n=len(rows),
        groups=len(groups),
        status=dict(Counter(r["change"] for r in rows)),
        before=list(map(sum, zip(*byarm[0]))),
        after=list(map(sum, zip(*byarm[1]))),
        wins=pos,
        losses=neg,
        p=sign(pos, neg),
        lower=statistics.mean(diffs.values()),
        upper=upper,
        diffs=diffs,
        raw_rewrites_kept=sum(r["rewrite"] for r in rows),
        paired=[paired([z[j] for z in byarm[0]], [z[j] for z in byarm[1]]) for j in range(3)],
    )


def analyse(rows, runs):
    core = [c for c in rows if c["split"] != "echo"]
    echoes = [c for c in rows if c["split"] == "echo"]
    results = []
    for c in core:
        r = {t: v[c["id"]] for t, v in runs.items()}
        a, b = [[r[k + s]["ok"] for s in "abc"] for k in "03"]
        change = classify(a, b)
        rewrite = change == "both correct" and any(
            r["0" + s]["answer"] != r["3" + s]["answer"] for s in "abc"
        )
        results.append(
            dict(
                c,
                before=a,
                after=b,
                change=change,
                lower=min(b) - max(a),
                upper=max(b) - min(a),
                rewrite=rewrite,
                observations=r,
                matched_loss=any(i > j for i, j in zip(a, b)),
            )
        )
    keys = [c["id"] for c in core]

    def noise(pairs):
        x, y = zip(*pairs)
        u = [v["ok"] for v in x]
        v = [w["ok"] for w in y]
        d = paired(u, v)
        return dict(
            n=len(x),
            **d,
            flips=d["fixes"] + d["losses"],
            answer_changes=sum(a["answer"] != b["answer"] for a, b in zip(x, y)),
        )

    drift = {}
    for k in "03":
        drift[k] = dict(
            same_order=noise((runs[k + "a"][key], runs[k + "c"][key]) for key in keys),
            reverse=noise((runs[k + "a"][key], runs[k + "b"][key]) for key in keys),
            echoes=noise(
                (runs[k + s][c["copy_of"]], runs[k + s][c["id"]]) for s in "abc" for c in echoes
            ),
            reversed_only=[
                key
                for key in keys
                if runs[k + "a"][key]["ok"]
                == runs[k + "c"][key]["ok"]
                != runs[k + "b"][key]["ok"]
            ],
        )

    def by(key, within):
        return {
            s: summarize([r for r in within if r[key] == s])
            for s in sorted(set(r[key] for r in within))
        }

    return dict(
        cases=results,
        by_split=by("split", results),
        by_domain=by("domain", [r for r in results if r["split"] == "fresh"]),
        drift=drift,
        repeatable_losses=[r["id"] for r in results if r["change"] == "lost"],
        anchor_risk=[r["id"] for r in results if r["split"] == "anchor" and r["matched_loss"]],
        grades={t: dict(Counter(w["status"] for w in rec.values())) for t, rec in runs.items()},
    )


def gate(summary, plan):
    require(set(summary) == set(plan["families"]), "all registered comparisons required")
    adj = holm({key: v["by_split"]["fresh"]["p"] for key, v in summary.items()})
    for k, v in summary.items():
        s = v["by_split"]["fresh"]
        reasons = []
        if s["groups"] < plan["min_groups"]:
            reasons.append("too few template groups")
        if s["lower"] < plan["min_gain"]:
            reasons.append("gain below the required floor")
        if adj[k] > plan["alpha"] or s["wins"] <= s["losses"]:
            reasons.append("insufficient evidence across templates")
        if plan["block_stable_losses"] and v["repeatable_losses"]:
            reasons.append("repeatable regression")
        if plan["block_anchor_losses"] and v["anchor_risk"]:
            reasons.append("prior guard lost on a paired run")
        v.update(
            holm=adj[k],
            blockers=reasons,
            decision="hold" if reasons else "eligible on this test only",
        )
    return summary


def replay(deck_path, trials):
    deck = deck_data(deck_path)
    return gate(
        {f: analyse(deck[2], load_family(f, trials, deck)) for f in deck[0]["families"]}, deck[0]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--trials", type=Path, default=Path("trials"))
    a = p.parse_args()
    obj = replay(a.deck, a.trials)
    write(a.out, obj)
    for k, v in obj.items():
        print(
            k, v["decision"], v["blockers"], v["by_split"]["fresh"]["status"], "Holm", v["holm"]
        )
