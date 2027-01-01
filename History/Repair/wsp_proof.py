"""A separate post-hoc audit for missed mathematical equivalence. Never changes the selection rule."""

import re, math
from pathlib import Path
from wsp_eval import registry, matched, raw
from wsp_verdict import require, read
from wsp_casebook import q_runs, verify_holdout


def proof(item, answer, stop="stop"):
    if stop != "stop":
        return None
    group = item["group"]
    target = item["expected"]
    prompt = item["prompt"]
    s = answer.strip()
    if group == "triple":
        m = re.fullmatch(
            r"How many ordered triples \(a,b,c\) of positive integers satisfy a \+ b \+ c = ([0-9]+)\?",
            prompt,
        )
        if m:
            n = int(m[1])
            if (
                n >= 3
                and math.comb(n - 1, 2) == target
                and s == f"<answer>C({n - 1},2) = {target}</answer>"
            ):
                return "positive triples by two separators"
    if group == "tab" and prompt.endswith("Sum only X values."):
        numbers = [int(z) for z in re.findall(r"\(X,(-?\d+)\)", prompt)]
        formula = " + ".join(f"({x})" if x < 0 else str(x) for x in numbers)
        if (
            len(numbers) == 3
            and sum(numbers) == target
            and s == f"X + X + X = {formula} = {target}"
        ):
            return "verified column and exact signed addends"
    if group == "cash":
        m = re.fullmatch(
            r"I bought (\d+) packets of (\d+) tickets each and used (\d+) tickets\. Then I received (\d+) tickets\. How many unused tickets remain\?",
            prompt,
        )
        if m:
            a, b, c, d = map(int, m.groups())
            if a * b - c + d == target and s in (
                f"**{target} tickets**",
                f"**{target} unused tickets**",
                f"{a} × {b} = {a * b}; {a * b} − {c} = {a * b - c}; {a * b - c} + {d} = **{target} unused tickets**",
            ):
                return "verified ticket balance"
    return None


def audit(root):
    runs = q_runs(root, registry(root), True)
    name = verify_holdout(root, runs)
    changes = []
    orders = []
    for suite, folder in [("blind", "heldout"), ("blindrev", "heldrev")]:
        order = {}
        for label in ("orig", "full", name):
            tag = ("q0" if label == "orig" else "q3") + label
            status = {r["id"]: r["done"].split()[5] for r in raw(root / folder / tag)}
            rows = order[label] = {}
            for key, row in runs[suite][label].items():
                reason = proof(row, row["answer"], status[key])
                if not row["ok"] and reason:
                    changes.append(
                        dict(
                            profile=label, id=key, suite=suite, reason=reason, answer=row["answer"]
                        )
                    )
                    row = dict(row, ok=1)
                rows[key] = row
        orders.append(order)
    return dict(
        credited=changes,
        comparisons={p: matched(orders, p, name)["stats"]["all"] for p in ("orig", "full")},
    )


if __name__ == "__main__":
    print(audit(Path.cwd())["comparisons"])
