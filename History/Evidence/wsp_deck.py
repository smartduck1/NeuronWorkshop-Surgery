"""Build a preregistered, counterbalanced short-answer experiment with paired perturbations."""

import argparse
import calendar
import datetime
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, obj):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def cases():
    data = []

    def add(group, domain, prompt, answer, split="fresh", kind="int"):
        key = group + str(1 + sum(r["group"] == group for r in data))
        data.append(
            dict(
                id=key,
                group=group,
                domain=domain,
                prompt=prompt,
                expected=answer,
                split=split,
                kind=kind,
            )
        )

    for a, b in [(391, 667), (551, 899)]:
        add(
            "gcd",
            "math",
            f"Find the largest positive integer that divides both {a} and {b} without a remainder.",
            math.gcd(a, b),
            "transfer",
        )
    for s in ("14379", "26389"):
        add(
            "digits",
            "logic",
            f"Use each digit of {s} exactly once. How many different even five-digit numbers can you make?",
            sum(int(x[-1]) % 2 == 0 for x in itertools.permutations(s)),
            "transfer",
        )
    for n in (3, 7):
        add(
            "closure",
            "python",
            f"Python 3 output as an integer?\nfs=[lambda: j+1 for j in range({n})]\nprint(sum(g() for g in fs))",
            n * n,
            "transfer",
        )
        add(
            "iter",
            "python",
            f"Python 3 output as an integer?\na=[4,8,2]; z=iter(a); next(z); a.extend([{n},9]); print(sum(z))",
            8 + 2 + n + 9,
            "transfer",
        )
        add(
            "keys",
            "python",
            f"Python 3 output as an integer?\nd=dict.fromkeys([0,False,1,True,{n},{n}.0,'{n}',None]); print(len(d))",
            len(dict.fromkeys([0, False, 1, True, n, float(n), str(n), None])),
            "transfer",
        )
    for n in (5, 8):
        add(
            "stars",
            "math",
            f"How many ordered triples of nonnegative integers have sum {n}?",
            math.comb(n + 2, 2),
        )
        add(
            "last",
            "math",
            f"Give the last two decimal digits of 7 to the power {n + 12} as an integer.",
            pow(7, n + 12, 100),
        )
        add(
            "tiling",
            "math",
            f"A 2 by {n} rectangle is tiled with identical 1 by 2 dominoes. Count all tilings, without identifying reflections.",
            sum(math.comb(n - j, j) for j in range(n // 2 + 1)),
        )
        add(
            "hand",
            "math",
            f"At a party of {n + 4}, everyone shakes hands once with each other person except for two pairs who skip it. Total handshakes?",
            math.comb(n + 4, 2) - 2,
        )
        add(
            "pairs",
            "math",
            f"Two fair six-sided dice are rolled. How many ordered outcomes sum to {n} or more?",
            sum(i + j >= n for i in range(1, 7) for j in range(1, 7)),
        )
        add(
            "lcm",
            "math",
            f"Two lights first flash together at time 0, then every {n * 3} and {n + 9} seconds respectively. At what positive second do they first coincide?",
            math.lcm(n * 3, n + 9),
        )
        add(
            "rect",
            "math",
            f"A grid has 3 rows and {n} columns of unit squares. How many axis-aligned rectangles have their corners on grid points?",
            6 * math.comb(n + 1, 2),
        )
        add(
            "factor",
            "math",
            f"How many trailing zeros does {n * 21}! have in decimal notation?",
            sum(n * 21 // 5**j for j in range(1, 5)),
        )
    for k in (2, 3):

        def py(name, code, ans):
            add(name, "python", "What integer does this Python 3 program print?\n" + code, ans)

        py("floor", f"print(-{k * 13 + 1} // 4)", -(k * 13 + 1) // 4)
        py("alias", f"x=[[1]]*{k + 2}; x[1]+=[8,9]; print(sum(map(len,x)))", 3 * (k + 2))
        py("slice", f"print(sum(list(range(16))[13:1:-{k}]))", sum(list(range(16))[13:1:-k]))
        py("truth", f"print(([] or 8) and (0 or {k}) + 4)", k + 4)
        py(
            "counter",
            f"from collections import Counter\nprint(len(Counter('balloon'*{k})))",
            len(Counter("balloon" * k)),
        )
        py("range", f"print(len(range(-4,14,{k + 2})))", len(range(-4, 14, k + 2)))
        py(
            "mut",
            f"def f(x, a=[]):\n    a.append(x)\n    return sum(a)\nf(5); f(7); print(f({k}))",
            12 + k,
        )
        py("xor", f"print(10 ^ {k} << 1)", 10 ^ k << 1)
    for y in (2024, 2100):
        add(
            "leap",
            "logic",
            f"How many days are in February {y} in the Gregorian calendar?",
            calendar.monthrange(y, 2)[1],
        )
        add(
            "dow",
            "logic",
            f"Give the full English weekday name for March 1, {y} (Gregorian calendar).",
            calendar.day_name[datetime.date(y, 3, 1).weekday()],
            kind="word",
        )
    for i in (0, 1):
        n = 12 + 5 * i
        add(
            "clock",
            "logic",
            f"Starting at 23:47, add {n + 13} minutes. Give the minute component only as an integer.",
            (47 + n + 13) % 60,
        )
        add(
            "pigeons",
            "logic",
            f"Socks come in {n} colors, with 30 socks of each color. How many must you draw blindly to guarantee three of the same color?",
            2 * n + 1,
        )
        add(
            "queue",
            "logic",
            f"Ria ranks {n}th from the front and 9th from the back. How many people are in this line?",
            n + 8,
        )
        add(
            "walk",
            "logic",
            f"I go {n} m north, 8 m east, 9 m south and 11 m west. What is my Manhattan distance from the start in meters?",
            abs(n - 9) + 3,
        )
        add(
            "binary",
            "logic",
            f"How many bit strings of length {6 + i} have exactly two ones and no adjacent ones?",
            math.comb(5 + i, 2),
        )
        add(
            "lock",
            "logic",
            f"How many {3 + i}-digit PINs using only digits 0 through 5 have no repeated digits? Leading zero is allowed.",
            math.perm(6, 3 + i),
        )
    for i, s in enumerate(("abracadabra", "mississippi")):
        add(
            "vowels",
            "text",
            f"Count the occurrences of lowercase vowels (a,e,i,o,u) in {s}.",
            sum(x in "aeiou" for x in s),
        )
        add(
            "unique",
            "text",
            f"Return the first letter that occurs exactly once in {s}.",
            next(c for c in s if s.count(c) == 1),
            kind="word",
        )
        code = ["CAT", "PINE"][i]
        add(
            "shift",
            "text",
            f"Shift every letter of {code} forward two places in the English alphabet. Give only the resulting letters.",
            "".join(chr(ord(c) + 2) for c in code),
            kind="word",
        )
        add("reverse", "text", f"Reverse the letters of {s}.", s[::-1], kind="word")
        add(
            "overlap",
            "text",
            f"How many overlapping occurrences of aba are in {'ab' * (5 + i) + 'a'}?",
            5 + i,
        )
        seq = [18, 6, 11, 6, 12 + i, 4, 33, 17 - i]
        add(
            "median", "data", f"Give the median of {seq}.", statistics.median(seq), kind="decimal"
        )
        add(
            "sort",
            "data",
            f"Return the three smallest DISTINCT values in {seq} in ascending order as a JSON array.",
            sorted(set(seq))[:3],
            kind="array",
        )
        add(
            "odd",
            "data",
            f"From {seq} give all odd integers in their original order as a JSON array.",
            [x for x in seq if x % 2],
            kind="array",
        )
        add(
            "index",
            "data",
            f"Take zero-based indices 1, 4 and 7 of {seq}. Give a JSON array in that order.",
            [seq[k] for k in (1, 4, 7)],
            kind="array",
        )
        add(
            "table",
            "data",
            f"Rows are (group, value): (A,8), (B,7), (A,-3), (A,{i + 10}), (B,11). Sum the values just for A.",
            15 + i,
        )
        add(
            "units",
            "data",
            f"A tiny file contains {2 + i} KiB plus 17 bytes. How many bytes in total?",
            1024 * (2 + i) + 17,
        )
        add(
            "hex",
            "data",
            f"Convert hexadecimal {['2F', 'B3'][i]} to decimal.",
            int(["2F", "B3"][i], 16),
        )
    return data


def generate(old, out):
    rows = cases()
    prior = json.loads((old / "suite.json").read_bytes())
    for r in prior:
        if r["id"] in ("arithmetic08", "reasoning12", "python06", "python07", "python12"):
            rows.append(dict(r, kind="int", domain=r["group"], group=r["id"], split="anchor"))
    if sum(x["split"] == "anchor" for x in rows) != 5 or len(
        set(r["prompt"] for r in rows)
    ) != len(rows):
        raise ValueError("wrong anchors or duplicate prompts")
    known = {r["prompt"] for r in prior + json.loads((old / "challenge.json").read_bytes())}
    if any(r["split"] != "anchor" and r["prompt"] in known for r in rows):
        raise ValueError("reuse of a previous prompt")
    rng = random.Random(771205)
    rng.shuffle(rows)
    for x in rows[:8]:
        rows.append(dict(x, id="echo_" + x["id"], split="echo", copy_of=x["id"]))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "a.json", rows)
    write(out / "b.json", list(reversed(rows)))
    bases = {x.split()[1]: x.split()[0] for x in (old / "base.sha256").read_text().splitlines()}
    plan = dict(
        version=1,
        orders={k: sha(out / (k + ".json")) for k in "ab"},
        bases=bases,
        families={"i": "Inkling-2-Mini", "q": "Qwen4-35B-A3B"},
        run_order=["0a", "3a", "3b", "0b", "0c", "3c"],
        schedule={"a": "a", "b": "b", "c": "a"},
        alpha=0.05,
        min_groups=30,
        min_gain=0.02,
        block_stable_losses=True,
        block_anchor_losses=True,
        primary="Fresh only. Both repeats and reversal must agree per prompt, otherwise count as worst plausible difference. Average paired correctness differences within template. Two-sided exact sign test on nonzero template differences with Holm across families. Require positive gain, no repeatable losses across fresh/transfer/anchor, and no anchor lost on any matched pass.",
        splits=dict(
            fresh="primary",
            transfer="near old findings",
            anchor="old findings",
            echo="within-run repeat only",
        ),
    )
    write(out / "plan.json", plan)
    ref = Path(__file__).resolve().parent / "deck/reference.json"
    with (out / "reference.json").open("xb") as f:
        f.write(ref.read_bytes())
    print(sha(out / "plan.json"), Counter(r["split"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    generate(a.old, a.out)
