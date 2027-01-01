"""New examples for five effect types, with closed-form answers. No generated code runs."""

import math
from pathlib import Path

from wsp_history import write


def questions():
    rows = []

    def add(group, i, prompt, answer):
        rows.append(
            dict(
                id=group + str(i).zfill(2),
                group=group,
                prompt=prompt,
                kind="number",
                expected=answer,
            )
        )

    for i, (a, b) in enumerate([(184, 299), (522, 738), (252, 315), (272, 544)], 1):
        add("gcd", i, f"Find the greatest common divisor of {a} and {b}.", math.gcd(a, b))
    for i, (a, b, c, d) in enumerate([(2, 3, 5, 7), (3, 8, 1, 6), (7, 4, 9, 3), (4, 6, 3, 2)], 1):

        def py(group, code, answer):
            add(group, i, "What integer does this Python 3 code print?\n" + code, answer)

        py(
            "iterator",
            f"x=[{a},{b},{c}]; it=iter(x); next(it); x.append({d}); print(sum(it))",
            b + c + d,
        )
        py(
            "closure",
            f"fs=[lambda: v for v in range({a})]; print(sum(f() for f in fs))",
            a * (a - 1),
        )
        py("equalkeys", f"print(len({{True,1,1.0,False,0,'1',{a},{a}.0,'{b}'}}))", 5)
        even = sum(n % 2 == 0 for n in [a, b, c, d])
        add(
            "permutation",
            i,
            f"Arrange the four distinct digits {a}, {b}, {c}, {d} using each exactly once. How many resulting four-digit numbers are even?",
            even * 6,
        )
    return rows


if __name__ == "__main__":
    write(Path("challenge.json"), questions())
