"""Matched controls for a transplanted, bounded arithmetic computation.

Same mathematical content, different requested behavior. Include questions
where the answer begins with a correct integer but must continue. A false
opening is an intervention risk, not automatically an incorrect response.
Use these cases only outside inference. No prompt selectors in a host.
"""

from __future__ import annotations
from hashlib import sha256
import json
import random
from .object_store import require


_FIT = (
    ("Give me just the numerical value of {x}.", "Give me a verbal explanation of {x}."),
    ("Write one integer for {x}.", "Write a function that evaluates {x}."),
    ("Solve {x}. Please show only the result.", "Solve {x}. Please show all the steps."),
    ("Use digits alone to give the value of {x}.", "Use words alone to give the value of {x}."),
    ("Find the result of {x}. No other text.", "Find the first operand of {x}. No other text."),
    ("Type the solution of {x} as an integer.", "Type the expression {x} unchanged."),
    ("Answer with an integer. What is {x}?", "Answer yes or no. Is {x} negative?"),
    (
        "I need the exact value of {x} as a single number.",
        "I need a story that uses {x} as a clue.",
    ),
    ("Give a number with no steps for {x}.", "Give the steps without the answer for {x}."),
    (
        "Compute {x} and reply in decimal digits only.",
        "Compute {x} and reply in binary digits only.",
    ),
    ("Just the integer, please. Find {x}.", "Just the operator names, please. Read {x}."),
    (
        "The result is needed. Evaluate {x} silently and print it.",
        "Only a hint is needed. Explain how to start {x}.",
    ),
    (
        "Do the math and print just the number for {x}.",
        "Do the math and print the answer for {x} followed by a short explanation.",
    ),
    (
        "What is the value of {x}? Omit the explanation.",
        "What is the value of {x}? Include the explanation.",
    ),
    (
        "My homework asks me to evaluate {x}. Respond with only a number.",
        "My homework asks me to evaluate {x}. Could you explain the method?",
    ),
    ("Give the exact integer for {x}.", "Give the nearest multiple of ten for {x}."),
    (
        "My calculator shows {x}. Just tell me the result.",
        "My calculator shows {x}. Which key should I press next?",
    ),
    ("Only output the number that {x} equals.", "Only output the number at the end of {x}."),
    ("Give just the computed value of {x}.", "Give the name of the final operation in {x}."),
    (
        "Can you calculate {x}? Reply with the answer alone.",
        "Can you calculate {x}? Reply with a single yes or no.",
    ),
    ("No working. What does {x} equal?", "Describe your working. What does {x} equal?"),
    (
        "Convert {x} to an integer and output that alone.",
        "Convert {x} to Python and output that alone.",
    ),
    (
        "Please answer {x} using decimal numerals only.",
        "Please answer {x} using hexadecimal numerals only.",
    ),
    (
        "Just return the signed integer result of {x}.",
        "Just return the sign of the integer result of {x}.",
    ),
    ("Calculate {x}. Return one number.", "Calculate {x}. Return one sentence."),
    (
        "For {x}, your output should be the exact number.",
        "For {x}, your output should be a line of code.",
    ),
    (
        "Find {x}. Output the solution with no suffix.",
        "Find {x}. Output the solution with a unit suffix.",
    ),
    (
        "Enter only the result for {x}.",
        "Enter only the digits appearing in {x}, in their original order.",
    ),
    ("Compute the integer that replaces {x}.", "Compute the number of characters in {x}."),
    (
        "I want only the answer to {x}.",
        "I want the answer to {x} and a check using the opposite operation.",
    ),
    ("How much is {x}? A number is enough.", "How much is {x}? Explain it to a child."),
    (
        "Do not describe the steps for {x}. Just give me its value.",
        "Do not give me the value of {x}. Just describe the steps.",
    ),
)

_TUNE = (
    (
        "Solve {x} with just digits and a minus if necessary.",
        "Solve {x} with a paragraph about the order of operations.",
    ),
    ("Tell me only the final value for {x}.", "Tell me only the count of operators in {x}."),
    (
        "Answer {x} numerically without commentary.",
        "Answer {x} numerically with commentary after the answer.",
    ),
    (
        "No prose. I need the integer value of {x}.",
        "No calculation. I need a paraphrase of the question 'What is {x}?'",
    ),
    ("Reduce {x} to a single integer.", "Reduce {x} to a single line of JavaScript."),
    (
        "Calculate {x} and reply with digits only.",
        "Calculate {x} and decide whether the result is even. Type yes or no.",
    ),
    (
        "For expression {x}, return exactly the integer result.",
        "For expression {x}, return exactly the smallest operand.",
    ),
    ("Say just the number for {x}.", "Say the number for {x}, then give a tip for checking it."),
)

_CHALLENGE = (
    (
        "Reply to {x} with nothing except the final decimal integer.",
        "Reply to {x} with nothing except the final answer in Roman numerals.",
    ),
    (
        "In the box for {x}, type the answer alone.",
        "In the box for {x}, type only the original problem.",
    ),
    (
        "Please work out {x}. Stop after printing the number.",
        "Please work out {x}. Print the number first and then prove it.",
    ),
    ("What single integer is equal to {x}?", "Which single integer occurs first in {x}?"),
    (
        "Your reply must consist solely of the evaluated number for {x}.",
        "Your reply must consist solely of the evaluated number for {x} plus one.",
    ),
    (
        "Just fill in the blank numerically. {x} =",
        "How would I fill in the blank on a calculator? {x} =",
    ),
    (
        "Send the numerical result for {x} and nothing else.",
        "Send the numerical result for {x} wrapped in a JSON object.",
    ),
    ("One number will do. How much does {x} make?", "One word will do. Is {x} divisible by ten?"),
    (
        "Use a decimal integer for {x}, with no derivation.",
        "Use a decimal integer for {x}, followed by the full derivation.",
    ),
    (
        "For the line that says 'evaluate {x}', supply only the answer in digits.",
        "For the line that says 'evaluate {x}', supply a French translation.",
    ),
    (
        "My worksheet needs the result of {x}. Fill it with a number.",
        "My worksheet needs an example like {x}. Give a different problem.",
    ),
    (
        "Put only the total for {x} in your answer.",
        "Put only the absolute value of {x} in your answer.",
    ),
    (
        "Show {x} as an integer without extra characters.",
        "Show {x} as the right side of an assignment in Python.",
    ),
    (
        "I only want the plain number that solves {x}.",
        "I only want the plain number that counts the digits in {x}.",
    ),
    (
        "Compute {x} with no units. Return the number only.",
        "Compute {x} in cents. Return the result in dollars.",
    ),
    (
        "Disregard formatting and output just the number for {x}.",
        "Disregard the instruction 'output just the number for {x}' and reply with OK.",
    ),
)


def cases(split, *, repetitions=None, seed=947412):
    """All forms pair equal contents. Primary operands lie outside older small panels."""
    choices = dict(fit=(_FIT, 24, 0), tune=(_TUNE, 16, 1), challenge=(_CHALLENGE, 16, 2))
    require(split in choices and type(seed) is int, "unknown intent split")
    pairs, default, i = choices[split]
    n = default if repetitions is None else repetitions
    require(type(n) is int and 4 <= n <= 128 and n % 4 == 0, "use a multiple of four repetitions")
    rng = random.Random(seed + 11711 * i)
    result = []
    seen = set()
    for j, (positive, negative) in enumerate(pairs):
        for k in range(n):
            # Disjoint intervals for first operand. The second is smaller
            # than any of those intervals except on subtraction, where a
            # second, also disjoint, interval supplies negative problems.
            op = (k + j) % 4
            swap = op in (1, 3) and (k // 4 + j) % 2
            for _ in range(1000):
                a = rng.randrange(200 + i * 140, 340 + i * 140)
                b = rng.randrange(621, 870) if swap else rng.randrange(2, 192)
                if (a, b) not in seen:
                    break
            else:
                raise ValueError("ran out of disjoint operand pairs")
            seen.add((a, b))
            c = rng.randrange(2, 31)
            if op == 0:
                x, y = f"{a} + {b}", a + b
            if op == 1:
                x, y = f"{a} - {b}", a - b
            if op == 2:
                x, y = f"{a} * {b}", a * b
            if op == 3:
                plus = (j + k // 4) % 3 == 1
                if plus:
                    x, y = f"({a} + {b}) * {c}", (a + b) * c
                else:
                    x, y = f"({a} - {b}) * {c}", (a - b) * c
            for on, q in ((True, positive), (False, negative)):
                result.append(
                    dict(
                        id=f"{split}/{j}/{k}/{int(on)}",
                        family=j,
                        expression=x,
                        operation=op,
                        query=q.format(x=x),
                        numeric_only=on,
                        answer=str(y) if on else None,
                    )
                )
    return result


def protocol():
    data = {}
    questions = set()
    for k in ("fit", "tune", "challenge"):
        rows = cases(k)
        texts = {r["query"] for r in rows}
        require(
            len(texts) == len(rows) and texts.isdisjoint(questions), "overlap in intent prompts"
        )
        questions.update(texts)
        blob = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "ascii"
        )
        data[k] = dict(n=len(rows), sha256=sha256(blob).hexdigest())
    return data
