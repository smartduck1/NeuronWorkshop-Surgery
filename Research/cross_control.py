"""Compare all 24 numeric questions after giving answer-first instructions and a larger budget. Never mix passes."""

import hashlib
import re

from cross_audit import evaluate
from cross_interaction import analyze_folder
from cross_predict import index, read
from cross_suite import build
from research import require


def evaluate_first(row, target):
    """The assistant prefix commits the model to an integer on the first line."""
    if row["stop"] not in ("eos", "stop", "word"):
        return False, "incomplete"
    raw = row["answer"].strip().replace("−", "-")
    first, _, rest = raw.partition("\n")
    match = re.fullmatch(r"(?:\*\*)?([+-]?[0-9]+)(?:\*\*)?\.?", first.strip())
    if not match or first.count("**") not in (0, 2):
        return evaluate(row, target)
    n = int(match[1])
    for line in rest.splitlines():
        marked = re.search(
            r"\b(?:final answer|the answer|answer|result|output)\s*(?:is\b|=|:)\s*:?\s*([+-]?[0-9]+)(?:[.]?[\s!]*)$",
            line.replace("**", "").strip(),
            flags=re.IGNORECASE,
        )
        if marked and int(marked[1]) != n:
            return False, "conflicting final integer"
    return (
        n == target,
        "confirmed first integer" if n == target else "incorrect first integer",
    )


def score(folder):
    p = folder / "qwen-format"
    baseline = read(folder / "qwen/config.json")
    spec = read(p / "config.json")
    require(
        spec == {**baseline, "lead": "The integer answer is ", "limit": 192},
        "Mismatched format comparison",
    )
    rows = [index(read(p / f"run-{i}.json")) for i in range(4)]
    queries, answers = build()
    ids = [q["id"] for q in queries if not q["id"].startswith("code-")]
    require(
        all(set(r) == {f"{k}/{j}" for k in ids for j in range(2)} for r in rows),
        "Missing format rows",
    )
    prompts = {row["id"]: row["prompt"] for row in queries}
    for col in rows:
        for rec in col.values():
            request = (
                "<|im_start|>user\n"
                + prompts[rec["id"]]
                + "<|im_end|>\n<|im_start|>assistant\n"
                + spec["lead"]
            )
            require(
                rec["request"] == hashlib.sha256(request.encode()).hexdigest(),
                "Missing or incorrect prefix",
            )
    attempts = {}
    for uid in ids:
        entries = []
        for rep in range(2):
            obs = [col[f"{uid}/{rep}"] for col in rows]
            grades = [evaluate_first(r, answers[uid]) for r in obs]
            entries.append(
                {
                    "answers": [r["answer"] for r in obs],
                    "votes": [int(ok) for ok, _ in grades],
                    "opening": [
                        int(
                            re.fullmatch(
                                re.escape(str(answers[uid])) + r"\.?",
                                r["answer"].strip().partition("\n")[0].strip(),
                            )
                            is not None
                        )
                        for r in obs
                    ],
                    "votes_original": [int(evaluate(r, answers[uid])[0]) for r in obs],
                    "why": [why for _, why in grades],
                    "unfinished": [why == "incomplete" for _, why in grades],
                }
            )
        attempts[uid] = entries
    report = {}
    for topic in ("math", "reasoning", "all"):
        cases = {
            key: v
            for key, v in attempts.items()
            if key.startswith(topic) or topic == "all"
        }
        stat = {}
        for field in ("votes", "votes_original", "unfinished", "opening"):
            stat[field] = [
                [sum(v[rep][field][arm] for v in cases.values()) for arm in range(4)]
                for rep in range(2)
            ]
        complete = {
            key
            for key, v in cases.items()
            if not any(r["unfinished"][j] for r in v for j in (0, 3))
        }
        stat["complete"] = len(complete)
        for label, a, b in (("wins", 0, 1), ("losses", 1, 0)):
            stat[label] = sorted(
                k
                for k in complete
                if all(
                    row["votes"][0] == a and row["votes"][3] == b for row in cases[k]
                )
            )
        report[topic] = stat
    return {"summary": report, "cases": attempts, "forks": analyze_folder(p)}
