"""New challenge deck. The Python code inside prompts is data and is never executed."""

import math
import random
from itertools import combinations, product
from pathlib import Path
from wsp_deck import sha, write
from wsp_verdict import read, require


def challenges():
    out = []

    def add(f, p, v, kind="int"):
        require(type(v) is (int if kind == "int" else str), "wrong reference type")
        out.append(dict(id=f + "x" + str(i), group=f, prompt=p, kind=kind, expected=v))

    for i, (a, b, c, d, e) in enumerate(
        [(8, 3, 7, 4, 6), (2, 8, 3, 6, 9), (6, 5, 9, 2, 8), (4, 9, 5, 3, 7)]
    ):
        x = [a, b, c, d]
        add(
            "append",
            f"Python 3. What integer prints?\ny={x}; cur=iter(y); next(cur); next(cur); y.extend([{e},{a}]); print(sum(cur))",
            c + d + e + a,
        )
        add(
            "front",
            f"Python 3 output? arr={x}; t=iter(arr); next(t); arr.insert(0,{e}); print(sum(t))",
            sum(x),
        )
        add(
            "delete",
            f"Python 3 output? z={x}; it=iter(z); next(it); del z[1]; z.append({e}); print(sum(it))",
            c + d + e,
        )
        add(
            "frozen",
            f"Python 3 output? v={x}; it=iter(v[:]); next(it); v.append({e}); print(sum(it))",
            sum(x[1:]),
        )
        add(
            "keysnew",
            f"Python 3 output? d={{False:{a}, 0:{b}, '0':{d}, True:{c}, 1.0:{e}}}; print(sum(d.values()))",
            b + d + e,
        )
        add(
            "combine",
            f"Python 3 output? fs=[lambda t=t: t+{a} for t in {x}]; print(fs[1]()+fs[3]())",
            b + d + 2 * a,
        )
        add(
            "neg",
            f"Python 3 output? print(sum(range({-a}, {b + e}, {d})))",
            sum(range(-a, b + e, d)),
        )
        factor = [37, 19, 23, 31][i]
        add(
            "gcdnew",
            f"What is the greatest common divisor of {(a + e) * factor} and {(b + d) * factor}?",
            math.gcd((a + e) * factor, (b + d) * factor),
        )
        n = 7 + i
        add(
            "bitsnew",
            f"Count length-{n} bit strings with exactly 3 ones and at least one zero between consecutive ones.",
            sum("11" not in "".join(x) and x.count("1") == 3 for x in product("01", repeat=n)),
        )
        add(
            "subsets",
            f"A box has {n + 2} different numbered counters. How many unordered selections of 3 counters without replacement are possible?",
            len(list(combinations(range(n + 2), 3))),
        )
        add(
            "triple",
            f"How many ordered triples (a,b,c) of positive integers satisfy a + b + c = {n + 2}?",
            sum(sum(u) == n + 2 for u in product(range(1, n + 2), repeat=3)),
        )
        add(
            "modular",
            f"Count integers k with {a} <= k <= {n * 12} and k mod {b} = 1.",
            sum(t % b == 1 for t in range(a, n * 12 + 1)),
        )
        add(
            "tab",
            f"Entries are [(X,{a}),(Y,{b}),(X,-{c}),(Z,{e}),(X,{d}),(Y,9)]. Sum only X values.",
            a - c + d,
        )
        word = ["tartare", "bookkeeper", "corroborate", "peppermint"][i]
        add("reverseword", f"Write {word} backwards in lowercase.", word[::-1], "word")
        add(
            "cash",
            f"I bought {a} packets of {b} tickets each and used {c} tickets. Then I received {d} tickets. How many unused tickets remain?",
            a * b - c + d,
        )
        add(
            "area",
            f"How many rectangles with sides on the grid lines are in a {a} by {d} array of unit cells? Include squares.",
            math.comb(a + 1, 2) * math.comb(d + 1, 2),
        )
        add(
            "distance",
            f"From coordinate 0 on a number line move {b} right, {a} left, {e} right, and {c} left. What is the absolute distance from zero?",
            abs(b - a + e - c),
        )
        add(
            "bytes",
            f"How many bytes are in {a} KiB plus {b * 10 + c} bytes?",
            a * 1024 + 10 * b + c,
        )
        add(
            "parity",
            f"Count even four-digit numbers formed without repetition using the digits {x}.",
            sum(k % 2 == 0 for k in x) * 6,
        )
        add(
            "meet",
            f"{n} people each shake hands with every other person once, except {i + 1} distinct pairs who do not meet. How many handshakes occur?",
            math.comb(n, 2) - 1 - i,
        )
    require(len(out) == len({r["prompt"] for r in out}) == 80, "duplicate prompt")
    random.Random(736398).shuffle(out)
    return out


def lock(root):
    rows = challenges()
    previous = {
        x["prompt"]
        for file in ("direct", "hard", "follow", "screen", "clock")
        for x in read(root / "suites" / (file + ".json"))
    }
    require(not any(c["prompt"] in previous for c in rows), "prior question")
    for name, panel in [("blind", rows), ("blindrev", rows[::-1])]:
        write(root / "suites" / (name + ".json"), panel)
    write(
        root / "policy.json",
        dict(
            suites={p.stem: sha(p) for p in sorted((root / "suites").glob("*.json"))},
            priority=["python12", "binary2", "stars1", "reverse2", "table2", "stars2"],
            older_guards=["gcd2", "hand1", "keys2", "ballot0b"],
            selection="Choose one candidate using screen and existing decks only. Protect iterator and cross-runtime fixes first, then other correct C7 answers. Freeze the winner before the new 80-question runs.",
            new_test="Two prompt orders. Count repairs and losses per question versus both parents. Count robust wins only when both passes agree. Any candidate loss of stable parent success blocks promotion. No tuning on this test.",
            clock_test="Require unchanged token sequences across six simulated steps and a second schedule with real delays, and a positive control that varies under wall-clock coupling. Keep legacy wall mode selectable.",
            grading="Use the earlier extended verifier with no new output-dependent rules. Unfinished or unsupported formats do not earn credit.",
        ),
    )
    print(sha(root / "policy.json"))


if __name__ == "__main__":
    lock(Path.cwd())
