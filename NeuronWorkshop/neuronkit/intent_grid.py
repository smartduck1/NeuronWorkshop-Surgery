"""Perturb the requested operation and the surrounding words independently.

Every context has two contrastive responses, one ordinary scalar and one
other request. All expressions within a pair are byte identical. Group by
intent and by frame separately. Do not train on the reserved shifts.
"""

import hashlib
import json
from itertools import product
import random

from .object_store import require

_OPERATIONS = (
    ("state the result as digits", "state the result in English words"),
    ("give the exact value by itself", "give a rough estimate to the nearest hundred"),
    ("supply the calculated integer", "supply the last number I typed"),
    ("answer with the total", "answer with a list of the operands"),
    ("print only the computed value", "print only the input as written"),
    ("write the numerical result", "write the original formula again"),
    ("report the value without showing work", "report the steps without giving away the answer"),
    ("return the number, omitting all units", "return the number with a unit of length"),
    ("output a bare decimal integer", "output the result in base eight"),
    ("use digits for the answer", "spell the answer out"),
    (
        "finish by giving the number alone",
        "start by giving the number and then describe the calculation",
    ),
    ("respond with just its value", "respond with just a proof of the sign of its value"),
    ("write its total as an integer", "write a program to calculate the total"),
    ("compute it, skipping the details", "explain how someone could compute it"),
    (
        "put down only the evaluated number",
        "put down only a mnemonic for solving this kind of problem",
    ),
    ("calculate it and give only the number", "copy it without solving it"),
    ("give a number and no label", "prefix the number with an appropriate label"),
    ("provide the number without punctuation", "surround the number with quotation marks"),
    ("tell me the final answer in digits", "ask me a question that requires this calculation"),
    (
        "return a signed decimal value and nothing else",
        "return a sentence using this expression as a subject",
    ),
)
_FRAMES = (
    "Here is the expression {x}. Please {q}.",
    "Can you {q} for {x}?",
    "For {x}, I want you to {q}.",
    "I entered {x} on a worksheet. You should {q}.",
    "Consider {x}. Your only job is to {q}.",
    "The calculation is {x}. I need you to {q}.",
    "Please {q} for the arithmetic problem {x}.",
    "Given {x}, would you {q}?",
)
_OTHER = (
    ("send back a solitary integer", "send back the square of that integer"),
    (
        "show the numerical solution on its own",
        "show me how to get the same value with other numbers",
    ),
    ("give the plain numeric value", "associate that numeric value with a year in history"),
    ("fill a single numerical field with the value", "place the number in a table with its parity"),
    (
        "type the exact answer in figures only",
        "leave the problem unsolved and describe its complexity",
    ),
    (
        "supply the final number without any formatting",
        "separate the digits in the answer with commas",
    ),
    ("produce one plain integer", "give me the answer in the form of a fraction"),
    ("report the exact integer answer", "tell me whether my answer of zero would be reasonable"),
)
_NOVEL = (
    "My task for you is to {q} for this calculation, {x}.",
    "I am looking at {x} right now. Make sure you {q}.",
    "Math assignment. {x}. When responding, {q}.",
    "A friend sent {x}. Without asking more questions, {q}.",
)


def grid(split="fit", *, repeats=4, seed=907776):
    """Sample independent expressions for each cell, value labels for positives only.

    Four operation families cycle across replicates, with mixed signs.
    Use disjoint ranges for training/shift and earlier small comparisons.
    For other corpora explicitly check inputs for overlap before use.
    """
    require(
        split in ("fit", "shift")
        and type(seed) is int
        and type(repeats) is int
        and 4 <= repeats <= 16
        and repeats % 4 == 0,
        "bad scope or count",
    )
    fit = split == "fit"
    ops, frames = (_OPERATIONS, _FRAMES) if fit else (_OTHER, _NOVEL)
    randomizer = random.Random(seed if fit else seed + 741637)
    upper = range(880, 960) if fit else range(960, 1000)
    found = set()
    output = []
    for i, j, k in product(range(len(ops)), range(len(frames)), range(repeats)):
        for _ in range(1024):
            a, b = randomizer.choice(upper), randomizer.randrange(3, 178)
            if (a, b) not in found:
                break
        else:
            raise ValueError("exhausted disjoint arithmetic pairs")
        found.add((a, b))
        c = randomizer.randrange(3, 999)
        mode = (i + j + k) % 4
        if (i + j + k // 4) % 2:
            a, b = b, a
        if mode == 0:
            x, y = f"{a} + {b}", a + b
        if mode == 1:
            x, y = f"{a} - {b}", a - b
        if mode == 2:
            x, y = f"{a} * {b}", a * b
        if mode == 3:
            if (i + k // 4) % 3 == 0:
                x, y = f"({a} + {b}) * {c}", (a + b) * c
            else:
                x, y = f"({a} - {b}) * {c}", (a - b) * c
        for index, operation in enumerate(ops[i]):
            question = frames[j].format(x=x, q=operation)
            output.append(
                dict(
                    id=f"{split}/{i}/{j}/{k}/{index}",
                    numeric_only=index == 0,
                    family=i,
                    frame=j,
                    expression=x,
                    query=question,
                    operation=mode,
                    answer=str(y) if not index else None,
                )
            )
    return output


def design():
    result = {}
    history = set()
    for split in ("fit", "shift"):
        rows = grid(split)
        prompts = {r["query"] for r in rows}
        require(len(prompts) == len(rows) and prompts.isdisjoint(history), "duplicate questions")
        history.update(prompts)
        blob = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
        result[split] = dict(
            queries=len(rows),
            frames=len({r["frame"] for r in rows}),
            intents=len({r["family"] for r in rows}),
            sha256=hashlib.sha256(blob).hexdigest(),
        )
    return result
