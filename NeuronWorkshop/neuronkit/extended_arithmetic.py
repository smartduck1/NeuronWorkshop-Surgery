"""Longer signed arithmetic. Separate the primary pair across all splits.

This is a proposed evaluation distribution, not an inference component.
Fit the response pathway on ordinary and independently substituted digit
histories. Never use supplied histories to grade an open generation.
"""

from __future__ import annotations

import random
from hashlib import sha256
import json
from .object_store import require
from .arithmetic import FORMS


EXTENDED = (
    "Compute {}. Only give the integer.",
    "Give me only the numerical value of {}.",
    "No explanation. What is the result of {}?",
    "Please calculate {}. Write just one number.",
    "What is {}? I need a number without commentary.",
    "Give only the signed integer equal to {}.",
)
NEW = (
    "Write the exact result of {} without any words.",
    "Respond with a single decimal integer for {}.",
    "Only an integer, please. What does {} equal?",
    "Please find the value of {} and type only that one number.",
    "Answer this with a number alone. What is {}?",
    "The answer to {} belongs in an integer field. Fill it in with the number alone.",
)


def panels(*, seed=761840, sizes=(1152, 192, 768), exclude=(), balanced=True):
    """All operands unsigned. Include zero output on deliberate cancellations.

    Addition covers carry chains. Differences alternate signs. Two-step
    questions exercise wide intermediate results and long signed products.
    The default balances the two wording families for each operation.
    Set balanced=False to reproduce the original unstratified draw.
    Per group of six, include two differences, a product and two mixed cases.
    """
    require(
        type(balanced) is bool
        and type(seed) is int
        and isinstance(sizes, (tuple, list))
        and len(sizes) == 3
        and all(type(n) is int and 12 <= n <= 32760 and n % 12 == 0 for n in sizes),
        "use three multiples of 12",
    )
    used = set()
    for t in exclude:
        require(len(t) == 2 and all(type(j) is int and j >= 0 for j in t), "invalid excluded pair")
        used.add(tuple(sorted(t)))
    result = {}
    for j, (name, count) in enumerate(zip(("train", "tune", "test"), sizes, strict=True)):
        rng = random.Random(seed + 102841 * j)
        rows = []
        forms = FORMS + NEW if name == "test" else FORMS + EXTENDED
        order = [[] for _ in range(6)]
        for i in range(count):
            k = i % 6
            for _ in range(8192):
                a, b = rng.sample(range(180, 1000), 2)
                if k == 1 and i // 6 % 23 == 4:
                    b = a
                if (k == 2 and a > b) or (k == 1 and a < b):
                    a, b = b, a
                if k == 5 and ((i // 6) % 2 == 0) == (a > b):
                    a, b = b, a
                pair = tuple(sorted([a, b]))
                if pair not in used:
                    break
            else:
                raise ValueError("insufficient pairs")
            used.add(pair)
            c = rng.randrange(100, 1000)
            if k == 0:
                x, y, task = f"{a} + {b}", a + b, "add"
            elif k in (1, 2):
                x, y, task = f"{a} - {b}", a - b, "subtract"
            elif k == 3:
                x, y, task = f"{a} * {b}", a * b, "multiply"
            elif k == 4:
                x, y, task = f"({a} + {b}) * {c}", (a + b) * c, "mixed"
            else:
                x, y, task = f"({a} - {b}) * {c}", (a - b) * c, "mixed"
            if not order[k]:
                if balanced:
                    # Interleave independently shuffled form families in
                    # pairs, even when the final block is incomplete.
                    familiar = rng.sample(range(6), 6)
                    fresh = rng.sample(range(6, 12), 6)
                    for left, right in zip(familiar, fresh, strict=True):
                        order[k].extend(rng.sample((left, right), 2))
                else:
                    order[k] = rng.sample(range(len(forms)), len(forms))
            ix = order[k].pop()
            rows.append(
                dict(
                    id=f"large/{name}/{i}",
                    task=task,
                    q=forms[ix].format(x),
                    answer=str(y),
                    group=list(pair),
                    unfamiliar=name == "test" and ix >= len(FORMS),
                    form=ix,
                    case=k,
                )
            )
        result[name] = rows
    return result


def describe(cases):
    return {
        k: dict(
            count=len(v),
            sha256=sha256(
                json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        for k, v in cases.items()
    }
