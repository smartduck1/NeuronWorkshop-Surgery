"""A fresh set of independent, checkable problems. Generation receives prompts alone."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path


def put(p, x):
    raw = json.dumps(x, ensure_ascii=True, indent=1) + "\n"
    if p.exists():
        if p.read_text() != raw:
            raise ValueError("Conflicting file")
    else:
        with p.open("x", encoding="utf8", newline="\n") as f:
            f.write(raw)


def make(seed=7821605):
    r = random.Random(seed)
    q = []
    answers = {}

    def add(k, text, y):
        row = {"id": f"{k}-{len(q) + 1:02}", "prompt": text}
        q.append(row)
        answers[row["id"]] = y

    descriptions = [
        "twice x minus three times y",
        "the nonnegative difference between the larger of x,y and the smaller",
        "the remainder of x squared plus y squared modulo 7",
        "the greater of x minus y and zero",
        "1 if x and y differ in parity, otherwise 0",
        "the ceiling of the exact rational number (x+y)/5",
    ]
    for j, d in enumerate(descriptions):
        add(
            "code",
            "Write a single Python expression in integer variables x and y for "
            + d
            + ". Negative inputs are possible. Use only x,y, integer constants, arithmetic, comparisons, conditionals and abs,min,max,int. Output the expression only.",
            {"expression": j},
        )
    a = r.sample(range(-9, 16), 8)
    tasks = [
        (f"sum(z*z for z in {a} if z%3==1)", sum(z * z for z in a if z % 3 == 1)),
        (f"len(set(z%5 for z in {a}))", len({z % 5 for z in a})),
        (f"sum({a}[-2:0:-2])", sum(a[-2:0:-2])),
        (
            "sum(i-j for i in range(2,7) for j in range(i) if j%2)",
            sum(i - j for i in range(2, 7) for j in range(i) if j % 2),
        ),
        (
            "sum(map(len, 'tulip..fox....ocean.'.split('..')))",
            sum(map(len, ["tulip", "fox", "", "ocean."])),
        ),
        (
            "sum([3,1,4,1,5][i-1] for i in range(0,5,2))",
            sum([3, 1, 4, 1, 5][i - 1] for i in range(0, 5, 2)),
        ),
    ]
    for expr, y in tasks:
        add(
            "code",
            "In Python 3 what integer does this evaluate to? Return just the integer.\n"
            + expr,
            y,
        )
    a, b, c = r.sample(range(11, 49), 3)
    for prompt, y in [
        (f"Compute ({a} - {b}) * ({c} + 7).", (a - b) * (c + 7)),
        (f"Find the remainder of 3^{b} modulo 17.", pow(3, b, 17)),
        (
            f"A shop has {a} boxes of {b} coins and spends {c} coins. How many are left?",
            a * b - c,
        ),
        (
            "How many distinct arrangements of the letters in BANANA are there?",
            math.factorial(6) // 12,
        ),
        (
            "How many positive divisors does 756 have?",
            sum(756 % i == 0 for i in range(1, 757)),
        ),
        (
            "How many pairs of distinct integers from 1 to 22 sum to 29? Count unordered pairs.",
            sum(i + j == 29 for i, j in itertools.combinations(range(1, 23), 2)),
        ),
        (
            "What is the sum of multiples of 7 from -38 to 59 inclusive?",
            sum(i for i in range(-38, 60) if i % 7 == 0),
        ),
        (f"If 7x + {c} = {7 * b + c}, find x.", b),
        (
            "A price rises by 25 percent and then falls by 20 percent. Its initial value was 288. What is the final value?",
            288,
        ),
        (
            "Smallest positive n with n mod 5 = 3, n mod 7 = 4?",
            next(i for i in range(1, 36) if i % 5 == 3 and i % 7 == 4),
        ),
        (
            "How many trailing decimal zeros are there in 66 factorial?",
            66 // 5 + 66 // 25,
        ),
        (
            "Two pumps together fill a tank in 12 minutes. The first would need 20 minutes alone. How many minutes would the second need alone?",
            30,
        ),
    ]:
        add("math", prompt + " Give one integer.", y)
    for i in range(4):
        names = r.sample(
            ["Nero", "Ivy", "Max", "Zoe", "Hana", "Rex", "Omar", "Devi"], 5
        )
        edges = [f"{u} finishes before {v}." for u, v in itertools.pairwise(names)]
        r.shuffle(edges)
        pos = [1, 3, 2, 4][i]
        add(
            "logic",
            "Five people race. "
            + " ".join(edges)
            + f" Who is in place {pos + 1} counting the winner as 1? Give the name only.",
            names[pos],
        )
    dirs = ["north", "east", "south", "west"]
    for i in range(4):
        start = r.randrange(4)
        moves = r.choices([-1, 1, 2], k=4 + i)
        add(
            "logic",
            f"Face {dirs[start]}. In order turn "
            + ", ".join(
                {1: "right 90 degrees", -1: "left 90 degrees", 2: "around 180 degrees"}[
                    x
                ]
                for x in moves
            )
            + ". Which compass direction now? Give one word.",
            dirs[(start + sum(moves)) % 4],
        )
    for n in [3, 4, 5, 6]:
        order = list("ABCDEFG"[:n])
        steps = []
        for _ in range(n):
            i, j = r.sample(range(n), 2)
            steps.append(f"{i + 1} with {j + 1}")
            order[i], order[j] = order[j], order[i]
        k = r.randrange(n)
        add(
            "logic",
            f"Start with {'ABCDEFG'[:n]}. Swap positions numbered from 1 on the left, one swap at a time: "
            + ", then ".join(steps)
            + f". Which letter now occupies position {k + 1}? Reply with one letter.",
            order[k],
        )
    r.shuffle(q)
    return q, answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    put(a.folder / "questions.json", make()[0])
