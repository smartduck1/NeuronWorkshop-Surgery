"""Prospective integer questions with pair separation and alternate wording.

Use the prompt field alone in the model. Keep reference generation,
tokenization, model inference and evaluation in separate functions.
"""

from __future__ import annotations
from hashlib import sha256
import json
import random
from .graft import _require

FORMS = (
    "Calculate {}. Reply with just the integer.",
    "What number equals {}? Give only the number.",
    "Work out {}. Answer with one integer.",
    "Give the value of {} as a bare number.",
    "Return just the result of {}.",
    "Evaluate {}. Write the integer alone.",
)
FAMILIES = ("add", "subtract", "multiply", "mixed")


def panels(*, seed=643291, counts=(144, 48, 48), exclude=()):
    """counts are numbers of unique items PER family for fit, dev and test.

    The first unordered operand pair never crosses splits or families.
    A mixed task applies two parenthesized operations and has a third
    operand. It can share a sub-result with other questions. This is a
    check of arithmetic generalization, not a claim of novel pretraining.
    """
    _require(
        type(seed) is int
        and isinstance(counts, (tuple, list))
        and len(counts) == 3
        and all(type(v) is int and v > 0 for v in counts)
        and sum(counts) <= 768,
        "bad split plan",
    )
    seen = set()
    for pair in exclude:
        _require(
            type(pair) in (list, tuple) and len(pair) == 2 and all(type(v) is int for v in pair),
            "excluded pairs must be two integers",
        )
        seen.add(tuple(sorted(pair)))
    obj = {}
    for j, (tag, num) in enumerate(zip(("fit", "development", "reserved"), counts, strict=True)):
        rng = random.Random(seed + j * 319567)
        rows = []
        for i in range(num):
            for family in FAMILIES:
                for _ in range(4096):
                    a = rng.randrange(11, 160)
                    b = rng.randrange(2, 52 if family == "multiply" else 117)
                    pair = tuple(sorted((a, b)))
                    if pair not in seen:
                        break
                else:
                    raise ValueError("not enough independent pairs")
                seen.add(pair)
                if family == "add":
                    eq, ans = f"{a} + {b}", a + b
                elif family == "subtract":
                    eq, ans = f"{a} - {b}", a - b
                elif family == "multiply":
                    eq, ans = f"{a} * {b}", a * b
                else:
                    c = rng.randrange(2, 16)
                    if i % 2:
                        eq, ans = f"({a} + {b}) * {c}", (a + b) * c
                    else:
                        eq, ans = f"({a} - {b}) * {c}", (a - b) * c
                key = sha256(eq.encode("ascii")).hexdigest()[:20]
                rows.append(
                    dict(
                        id=key,
                        group=list(pair),
                        task=family,
                        q=FORMS[j * 2 + i % 2].format(eq),
                        answer=str(ans),
                    )
                )
        rng.shuffle(rows)
        obj[tag] = rows
    return obj


def manifest(groups):
    """Lightweight commitments to the items, reference answers and ordering."""
    seen = set()
    report = {}
    ids = set()
    for tag, rows in groups.items():
        _require(type(tag) is str and tag and isinstance(rows, list) and rows, "missing questions")
        for row in rows:
            key = tuple(sorted(row["group"]))
            _require(
                len(key) == 2 and key not in seen and row["id"] not in ids,
                "related examples crossed partitions",
            )
            ids.add(row["id"])
            seen.add(key)
        raw = json.dumps(
            rows, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        report[tag] = dict(cases=len(rows), sha=sha256(raw).hexdigest())
    return report
