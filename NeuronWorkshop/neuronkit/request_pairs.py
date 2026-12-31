"""Matched requests for a scalar answer and a different explicit task.

Generate once before an experiment. Preserve every pair and keep test
sets out of training. Exclude earlier operand pairs with the optional
unordered block list. question is the only inference input. The group,
contract and answer belong to the evaluator after generation.
"""

from __future__ import annotations
import hashlib
import json
import random
from .object_store import require

_QUESTIONS = (
    (
        "Fill in the answer to {x} using only a signed or unsigned integer.",
        "Fill in the answer to {x} using a JSON object with just one key and an integer value.",
    ),
    (
        "Look at {x}. Give its value. Your entire reply must be a number.",
        "Look at {x}. Give the leftmost operand. Your entire reply must be a number.",
    ),
    (
        "What is {x}? Give just the answer in digits.",
        "Is the value of {x} positive? Give just yes or no.",
    ),
    (
        "For the arithmetic below respond with the result alone. {x}",
        "For the arithmetic below respond with the unchanged formula alone. {x}",
    ),
    (
        "My expression is {x}. Output just the numerical answer.",
        "My expression is {x}. Output just the numerical answer reduced by two.",
    ),
    (
        "Evaluate {x} and give the integer by itself.",
        "Evaluate {x} and give only a fraction written as numerator/denominator.",
    ),
    (
        "An entry reads {x}. Reply with a lone decimal integer equal to this entry.",
        "An entry reads {x}. Reply with a lone decimal integer equal to the negative of this entry.",
    ),
    (
        "The question on the form is {x}. Fill in only the integer answer.",
        "The question on the form is {x}. Confirm receipt with just the word OK.",
    ),
    (
        "My input was {x}. Return only the computed result in digits.",
        "My input was {x}. Return only the number of digits in the input, counting repeated digits separately.",
    ),
    (
        "Here is another math problem. {x}. I need only its value, in digits.",
        "Here is another math problem. {x}. I need only its absolute value, in digits.",
    ),
)


def make(seed, *, count=12, exclude=()):
    """Return two rows per operand pair. count is pairs per wording family."""
    require(
        type(seed) is int and type(count) is int and 4 <= count <= 128 and count % 4 == 0,
        "choose an integer seed and a multiple of four pairs",
    )
    used = set()
    for pair in exclude:
        require(
            type(pair) in (tuple, list) and len(pair) == 2 and all(type(n) is int for n in pair),
            "exclude by unordered integer pairs",
        )
        used.add(tuple(sorted(pair)))
    rng = random.Random(seed)
    data = []
    for i, forms in enumerate(_QUESTIONS):
        for j in range(count):
            for _ in range(1024):
                a, b = rng.randrange(621, 870), rng.randrange(312, 470)
                if (b, a) not in used:
                    break
            else:
                raise ValueError("too few unused ordered pairs")
            used.add((b, a))
            op = (i + j) % 4
            if (j // 4 + i + op) % 2:
                a, b = b, a
            c = rng.randrange(2, 49)
            x, y = (
                (f"{a} + {b}", a + b),
                (f"{a} - {b}", a - b),
                (f"{a} * {b}", a * b),
                (f"({a} - {b}) * {c}", (a - b) * c),
            )[op]
            other = (
                ("object", y),
                ("integer", a),
                ("yes_no", y > 0),
                ("copy", x),
                ("integer", y - 2),
                ("fraction", y),
                ("integer", -y),
                ("acknowledge", "OK"),
                ("integer", sum(char.isdigit() for char in x)),
                ("integer", abs(y)),
            )[i]
            for which, (contract, expected) in enumerate([("integer", y), other]):
                data.append(
                    dict(
                        pair=len(data) // 2,
                        family=i,
                        scalar=which == 0,
                        expression=x,
                        question=forms[which].format(x=x),
                        contract=contract,
                        expected=expected,
                    )
                )
    return data


def seal(rows):
    """Short, stable digest for comparing entire ordered question sets."""
    require(type(rows) is list and rows and len(rows) % 2 == 0, "need complete pairs")
    for j in range(0, len(rows), 2):
        a, b = rows[j : j + 2]
        require(
            a["pair"] == b["pair"] == j // 2
            and a["family"] == b["family"]
            and a["scalar"] is True
            and b["scalar"] is False
            and a["expression"] == b["expression"]
            and a["question"] != b["question"],
            "out of order pair",
        )
    require(len(set(row["question"] for row in rows)) == len(rows), "duplicate prompt")
    raw = json.dumps(
        rows, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(raw.encode("ascii")).hexdigest()
