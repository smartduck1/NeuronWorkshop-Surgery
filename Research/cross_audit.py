"""Compare real generated outputs, stable wins, failures and forecasts on independent repeated runs."""

from __future__ import annotations

import ast
import itertools
import re

from cross_conflicts import ledger
from cross_interaction import analyze_folder
from cross_predict import digest, forecast, index, read
from cross_suite import build
from cross_value import forecast_value
from reason_grade import compute, grade, plain
from research import require


def reference(j, x, y):
    # Independent definitions, including signed inputs and zero.
    return (
        min(x * 3, y + 4),
        abs(x - 2 * y),
        abs(x * y) % 10,
        sum(n < 0 for n in (x, y)),
        (x - y) // 6 * 6,
        (x * x if x > 0 else 0) + (y * y if y > 0 else 0),
    )[j]


def evaluate(row, target, strict=False):
    if row["stop"] not in ("eos", "stop", "word"):
        return False, "incomplete"
    text = plain(row["answer"]).strip()
    if type(target) is int:
        if not strict:
            # Handle a clearly marked final line. Never extract an arbitrary last number.
            raw = row["answer"].strip()
            last = plain(raw.splitlines()[-1]) if raw else ""
            if len(raw.splitlines()) > 1 and re.fullmatch(
                r"(?:final answer|answer|result|output|the answer is)\s*[:=]?\s*[-+−]?\d+[.]?",
                last,
                flags=re.IGNORECASE,
            ):
                text = re.sub(r"^final answer", "answer", last, flags=re.IGNORECASE)
            elif "\n" in raw and "=" in raw:
                text = re.sub(r"\*\*([-+]?\d+)\*\*", r"\1", raw).replace("\n", " ")
        # Accept common boxed and markdown forms, including an explicit final numeric answer.
        text = re.sub(
            r"^(?:answer|result|output|the answer is)\s*[:=]?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = plain(text).strip().replace("−", "-")
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", text):
            text = text.replace(",", "")
        good, why = grade({"answer": text, "stop": "stop"}, target)
        return good, why if good else (
            "incorrect integer"
            if re.fullmatch(r"[+-]?\d+\.?", text)
            else "unverified format"
        )
    if len(text) > 512:
        return False, "too long"
    try:
        node = ast.parse(text, mode="eval").body
        if isinstance(node, ast.Lambda) and ast.unparse(node.args) == "x, y":
            node = node.body
        tree = list(ast.walk(node))
        if (
            len(tree) > 90
            or sum(isinstance(n, ast.Pow) for n in tree) > 3
            or any(
                isinstance(n, ast.Constant)
                and (type(n.value) is not int or n.value.bit_length() > 32)
                for n in tree
            )
        ):
            return False, "outside expression limits"
        inputs = [*range(-12, 13), -1021, 137, 859]
        for x, y in itertools.product(inputs, repeat=2):
            z = compute(node, x, y)
            expected = reference(target["expression"], x, y)
            if z != expected:
                return (
                    False,
                    f"x={x}, y={y} expected {expected}, observed {str(z)[:70]}",
                )
        return True, "784 matching examples"
    except (
        ArithmeticError,
        KeyError,
        TypeError,
        ValueError,
        RecursionError,
        SyntaxError,
        OverflowError,
    ):
        return False, "unverified expression"


def divergence(a, b):
    u, v = a["scores"], b["scores"]
    k = next(
        (j for j, (r, s) in enumerate(zip(u, v)) if r[0] != s[0]), min(len(u), len(v))
    )
    if k == len(u) == len(v):
        return None

    def describe(rows):
        if k >= len(rows):
            return None
        token, _, other, x, y = rows[k]
        return [token, other, x - y]

    return {"token": k + 1, "prior": describe(u), "candidate": describe(v)}


def summarize(p):
    questions, labels = build()
    require(read(p.parent / "queries.json") == questions, "Different problem set")
    cfg = read(p / "config.json")
    require(
        cfg["suite"] == digest(p.parent / "queries.json")
        and cfg["reps"] == 2
        and cfg["scale"] == 1.08,
        "Wrong run",
    )
    require(read(p / "forecast.json") == forecast(p), "Blind forecast changed")
    pred = read(p / "forecast.json")["pred"]
    frozen = read(p / "quality.json")
    require(frozen == forecast_value(p), "Outcome forecast changed")
    values = frozen["pred"]
    raw = [index(read(p / f"run-{i}.json")) for i in range(4)]
    keys = {f"{k}/{j}" for k in labels for j in range(2)}
    require(all(set(x) == keys for x in raw), "Missing observations")
    cases = {}
    forks = analyze_folder(p)
    for q in questions:
        uid = q["id"]
        attempts = []
        for j in range(2):
            key = f"{uid}/{j}"
            obs = [x[key] for x in raw]
            verdict = [evaluate(r, labels[uid]) for r in obs]
            shift = [divergence(obs[0], row) for row in obs[1:]]
            bits = [int(v[0]) for v in verdict]
            alarm = pred[key]
            event = shift[2]
            attempts.append(
                {
                    "votes": bits,
                    "original_grade": [
                        int(evaluate(row, labels[uid], True)[0]) for row in obs
                    ],
                    "unfinished": [why == "incomplete" for ok, why in verdict],
                    "answers": [r["answer"] for r in obs],
                    "why": [r[1] for r in verdict],
                    "divergence": shift,
                    "forecast": alarm,
                    "quality": values[key],
                    "changed": obs[0]["answer"] != obs[3]["answer"],
                    "exact_step": bool(
                        event
                        and alarm["rival"] is not None
                        and event["candidate"]
                        and event["token"] == 1 + alarm["step"]
                        and event["candidate"][0] == alarm["rival"]
                    ),
                }
            )
        same = [attempts[0]["votes"][i] == attempts[1]["votes"][i] for i in range(4)]
        cases[uid] = {
            "runs": attempts,
            "prompt": q["prompt"],
            "key": str(labels[uid]) if type(labels[uid]) is int else "784 input pairs",
            "consistent": all(same),
            "interaction": forks["cases"][uid],
        }
    report = {}
    for domain in ("code", "math", "reasoning", "all"):
        group = {
            k: v
            for k, v in cases.items()
            if domain == "all" or k.split("-")[0] == domain
        }
        stable = {k: v["runs"][0]["votes"] for k, v in group.items() if v["consistent"]}
        wins = [k for k, (a, _, _, b) in stable.items() if not a and b]
        losses = [k for k, (a, _, _, b) in stable.items() if a and not b]
        first = [v["runs"][0] for v in group.values()]
        report[domain] = {
            "n": len(group),
            "incomplete": [
                [
                    sum(r["runs"][j]["unfinished"][i] for r in group.values())
                    for i in range(4)
                ]
                for j in range(2)
            ],
            "strict": [
                [
                    sum(r["runs"][j]["original_grade"][i] for r in group.values())
                    for i in range(4)
                ]
                for j in range(2)
            ],
            "graded_gains": [
                k
                for k in wins
                if not any(r["unfinished"][i] for i in (0, 3) for r in group[k]["runs"])
            ],
            "graded_losses": [
                k
                for k in losses
                if not any(r["unfinished"][i] for i in (0, 3) for r in group[k]["runs"])
            ],
            "correct": [
                [
                    sum(r["runs"][j]["votes"][i] for r in group.values())
                    for i in range(4)
                ]
                for j in range(2)
            ],
            "unstable": [k for k in group if k not in stable],
            "gains": wins,
            "losses": losses,
            "joint_only_losses": [k for k in losses if stable[k][1:3] == [1, 1]],
            "joint_only_gains": [k for k in wins if stable[k][1:3] == [0, 0]],
            "both_correct_changed": sum(
                t["changed"] and t["votes"][0] and t["votes"][3] for t in first
            ),
            "changed": sum(t["changed"] for t in first),
            "quality": {
                tag: {
                    "n": sum(t["quality"]["decision"] == tag for t in first),
                    "gains": sum(
                        t["quality"]["decision"] == tag
                        and t["votes"][0] == 0
                        and t["votes"][3] == 1
                        for t in first
                    ),
                    "losses": sum(
                        t["quality"]["decision"] == tag
                        and t["votes"][0] == 1
                        and t["votes"][3] == 0
                        for t in first
                    ),
                }
                for tag in ("gain", "loss", "stable", "abstain")
            },
            "flags": sum(t["forecast"]["risk"] for t in first),
            "flagged_losses": sum(
                group[k]["runs"][0]["forecast"]["risk"] for k in losses
            ),
            "resolved": sum(t["forecast"]["rival"] is not None for t in first),
            "exact": sum(t["exact_step"] for t in first),
            "diverged": sum(bool(t["divergence"][2]) for t in first),
            "no_divergence": sum(not t["divergence"][2] for t in first),
            "mixed_calls": sum(t["forecast"]["kind"] == "mixed" for t in first),
            "partial": sum(
                t["forecast"]["kind"] in ("partial", "unresolved") for t in first
            ),
        }
    return {
        "summary": report,
        "questions": cases,
        "metadata": cfg,
        "repair": ledger(cases),
        "forks": forks["summary"],
    }


def audit(folder):
    for name in ("dory", "qwen"):
        g = summarize(folder / "cross" / name)
        from cross_receipt import verify

        require(verify(folder / "cross" / name), "Receipt order changed")
        print(name, g["summary"]["all"])
        print("Combined first-fork check", g["forks"])
