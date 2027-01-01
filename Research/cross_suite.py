"""Fresh short-answer problems. Write the prompts alone for generation. Keep keys out of the model runners."""

import argparse
import itertools
import math
import random
from pathlib import Path

from reason_suite import make, put


def build(seed=671409):
    rng = random.Random(seed)
    questions = []
    answers = {}

    def add(domain, question, answer):
        uid = f"{domain}-{len(questions) + 1:02}"
        questions.append({"id": uid, "prompt": question})
        answers[uid] = answer

    for j, task in enumerate(
        [
            "the smaller of three times x and y plus 4",
            "the distance between x and twice y on a number line",
            "the last decimal digit of the absolute value of x times y",
            "the number of strictly negative values among x and y (0, 1 or 2)",
            "the largest multiple of 6 that is less than or equal to x minus y",
            "the sum of the squares of the positive parts of x and y, where the positive part of z is max(0,z)",
        ]
    ):
        add(
            "code",
            f"Return one Python expression for {task}. Inputs x and y can be negative integers. Use arithmetic, if/else, comparisons, min, max, abs or int. No explanation.",
            {"expression": j},
        )
    v = rng.sample(range(-8, 15), 7)
    for expr, target in [
        (f"sum(a % 4 for a in {v} if a < 6)", sum(x % 4 for x in v if x < 6)),
        (f"sum({v}[::-2])", v[6] + v[4] + v[2] + v[0]),
        ("len('ababcababa'.replace('aba','X'))", 6),
        ("sum(2*i + j for i in range(4) for j in range(i))", 32),
        ("int('213', 4) - int('110', 2)", 33),
        ("sum(i for i,c in enumerate('mississippi') if c=='s')", 16),
    ]:
        add(
            "code",
            "Evaluate this Python 3 expression. Only output the resulting integer.\n"
            + expr,
            target,
        )
    a, b, c = rng.sample(range(16, 33), 3)
    for task, target in [
        (f"Compute {a} * ({b}+2) - {c}.", a * (b + 2) - c),
        (f"A machine makes {b} units every 8 minutes. How many in 72 minutes?", b * 9),
        ("Which positive integer is 37.5 percent of 216?", 81),
        ("What is the least common multiple of 18, 24 and 30?", math.lcm(18, 24, 30)),
        (
            "How many integers from 10 through 90 inclusive are divisible by 4 or 6?",
            sum(i % 4 == 0 or i % 6 == 0 for i in range(10, 91)),
        ),
        ("If the roots of x^2 - 11x + 28 are r and s, what is r^2+s^2?", 65),
        ("A rectangle has perimeter 62 and length 18. What is its area?", 234),
        (
            f"How many ways can two people be chosen from {a} people, in any order?",
            math.comb(a, 2),
        ),
        (
            "How many three-digit positive integers have strictly increasing digits?",
            math.comb(9, 3),
        ),
        ("A fraction equals 5/8. Its numerator is 65. What is the denominator?", 104),
        (
            "A car travels 60 km at 30 km/h and returns 60 km at 60 km/h. What is its average speed in km/h?",
            40,
        ),
        (
            "A bag contains five red, three black, and four white balls. How many pairs of different colors can be chosen?",
            47,
        ),
    ]:
        add("math", task + " Give only the integer.", target)
    seats = [
        s
        for s in itertools.permutations(range(1, 5))
        if s[1] == s[0] + 1 and s[2] < s[0] and s[3] == 4
    ]
    assert len(seats) == 1
    for task, target in [
        (
            "Today is Tuesday. What weekday is 53 days later? Use Monday=1 through Sunday=7.",
            (1 + 53) % 7 + 1,
        ),
        (
            "Ada finished ahead of Bea and behind Cy. Di came after Bea. What was Ada's rank if these four competed?",
            2,
        ),
        (
            "A clock shows 22:35. After 190 minutes what is the hour on a 24-hour clock?",
            1,
        ),
        (
            "Start facing south. Turn right, turn right again, then left. Encode north as 1, east 2, south 3, west 4. What is your direction?",
            4,
        ),
        (
            "A square table has one person on each side. Starting from Eva and moving clockwise the order is Eva, Hal, Uma, Jon. Encode the person opposite Hal as Eva=1, Hal=2, Uma=3, Jon=4.",
            4,
        ),
        (
            "A,B,C,D sit in positions 1 through 4. B is immediately after A. C is before A. D is in position 4. Where is B?",
            seats[0][1],
        ),
        (
            "You start with 12 counters. Repeat three times in order: remove 2 counters then double what remains. How many remain?",
            68,
        ),
        (
            "A cube painted on every face is split into 27 equal small cubes. How many small cubes have exactly one painted face?",
            6,
        ),
        (
            "A queue has 22 people. Eli is 8th from the front. Three people ahead of Eli leave. Now what is Eli's position from the back?",
            15,
        ),
        (
            "All nims are paks. No paks are lurs. Can some nims be lurs? Encode yes as 1 and no as 0.",
            0,
        ),
        (
            "A keypad code uses digits 2,5,9 exactly once each. The first is larger than the last, and the middle is the smallest. What is the code?",
            925,
        ),
        (
            "A train leaves every 14 minutes starting 08:03. You arrive at 08:50. How many minutes until the next train?",
            9,
        ),
    ]:
        add("reasoning", task + " Return just the integer.", target)
    assert not {r["prompt"] for r in questions} & {r["prompt"] for r in make()[0]}
    return questions, answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    put(p.parse_args().dest, build()[0])
