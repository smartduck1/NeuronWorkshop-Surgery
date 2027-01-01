"""Audit uncredited, checkable explanations without editing the frozen test or replacing its scores."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from wsp_deck import sha, write
from wsp_equivalence import equivalent
from wsp_verdict import (
    analyse,
    batch,
    deck_data,
    gate,
    load_family,
    read,
    require,
    unwrap,
)


def review(c, answer, stop="stop"):
    ok, why = equivalent(c, answer, stop)
    if why != "format":
        return ok, why
    text = unwrap(answer)
    group = c["group"]
    prompt = c["prompt"]
    target = c["expected"]
    if group == "shift":
        # Check every mapping and a single complete answer, with optional separator.
        form = re.fullmatch(r"([A-Za-z]\s*(?:→|->)[A-Za-z\s,→>\-]*?)\s*:\s*([^\n:]+)", text)
        if form and equivalent(c, form[1] + " " + form[2])[0]:
            return True, "verified mapping with colon"
    if c["kind"] != "int":
        return ok, why
    if group == "signed":
        field = re.fullmatch(r"Sum\s*=\s*(-?\d+)", text, re.I)
        if field and int(field[1]) == target:
            return True, "verified sum field"
    if group == "inventory":
        task = re.fullmatch(
            r"A stock of (\d+) items (gains|loses) (\d+) boxes of (\d+) items each\..*", prompt
        )
        proof = re.fullmatch(r"(\d+)\s*([+-])\s*\((\d+)\s*[*×]\s*(\d+)\)\s*=\s*(\d+) items", text)
        if task and proof:
            a, b, d = map(int, (task[1], task[3], task[4]))
            op = 1 if task[2] == "gains" else -1
            if (
                [int(proof[j]) for j in (1, 3, 4)] == [a, b, d]
                and proof[2] == ("+" if op == 1 else "-")
                and a + op * b * d == int(proof[5]) == target
            ):
                return True, "verified inventory arithmetic"
    if group == "paths":
        xy = re.search(r"to \((\d{1,2}),(\d{1,2})\) on a unit grid", prompt)
        letters = re.search(r"letters in (R{1,50}U{1,50})\?", prompt)
        m = re.fullmatch(r"C\s*\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)\s*=\s*(\d+)", text, re.I)
        if m and (xy or letters):
            a, b = map(int, xy.groups()) if xy else (letters[1].count("R"), letters[1].count("U"))
            if (
                int(m[1]) == a + b
                and int(m[2]) in (a, b)
                and int(m[3]) == target == math.comb(a + b, a)
            ):
                return True, "verified grid path coefficient"
    if group == "stride":
        exact = re.search(r"range\((\d{1,3}),(\d{1,3}),-(\d{1,3})\)", prompt)
        words = re.fullmatch(
            r"Starting at (\d{1,3}), repeatedly subtract (\d{1,3})\. Sum the terms strictly greater than (\d{1,3}), including the start\.",
            prompt,
        )
        m = re.fullmatch(r"(\d+(?:\s*\+\s*\d+)+)\s*=\s*(\d+)", text)
        if m and (exact or words):
            start, end, step = map(
                int, exact.groups() if exact else (words[1], words[3], words[2])
            )
            vals = [int(t) for t in m[1].split("+")]
            if (
                step > 0
                and vals == list(range(start, end, -step))
                and sum(vals) == target == int(m[2])
            ):
                return True, "verified range and sum"
    if group in ("bytes", "units"):
        quantities = list(map(int, re.findall(r"\d+", prompt)))
        if len(quantities) == 2 and "KiB" in prompt and "bytes" in prompt:
            a, b = quantities
            if 1024 * a + b == target:
                if re.fullmatch(str(target) + r"\s+bytes\.?", text, re.I):
                    return True, "correct byte count"
                proof = rf"{a} KiB = {a} [*×] 1024 = {1024 * a} bytes; {1024 * a} \+ {b} = {target} bytes\.\s+{target}"
                if re.fullmatch(proof, text):
                    return True, "verified conversion and sum"
    if group == "binary":
        task = re.fullmatch(
            r"How many binary sequences of length (\d{1,3}) contain exactly three ones, with no two ones consecutive\?",
            prompt,
        )
        m = re.fullmatch(r"C\s*\(\s*(\d{1,3})\s*,\s*3\s*\)\s*=\s*(\d+)", text, re.I)
        if (
            task
            and m
            and int(task[1]) - 2 == int(m[1])
            and math.comb(int(m[1]), 3) == target == int(m[2])
        ):
            return True, "verified nonadjacent triple count"
    if group == "table" and prompt.endswith("Sum only transactions of type K."):
        nums = [int(x) for x in re.findall(r"\(K,(-?\d+)\)", prompt)]
        m = re.fullmatch(r"(-?\d+(?:\s*\+\s*-?\d+)+)\s*=\s*(-?\d+)", text)
        if m and nums == [int(x) for x in m[1].split("+")] and sum(nums) == int(m[2]) == target:
            return True, "all matching transactions verified"
    return ok, why


def updated(rows, runs):
    index = {r["id"]: r for r in rows}
    out = {}
    credits = []
    for arm, group in runs.items():
        out[arm] = {}
        for key, old in group.items():
            stop = "length" if old["status"] == "incomplete" else "stop"
            ok, why = review(index[key], old["answer"], stop)
            require(int(ok) >= old["ok"], "review removed credit")
            if int(ok) > old["ok"]:
                credits.append(dict(id=key, run=arm, basis=why, answer=old["answer"]))
            out[arm][key] = dict(old, status=why, ok=int(ok))
    return out, credits


def main_scores(root):
    data = deck_data(root / "deck")
    out = {}
    for name in "iq":
        raw = load_family(name, root / "trials", data)
        verified, notes = updated(data[2], raw)
        out[name] = dict(analyse(data[2], verified), accepted=notes)
    return gate(out, data[0])


def corrections(root, paths):
    suites = {
        sha(root / k): read(root / k)
        for k in [
            "state/cases.json",
            "panel.json",
            "deck/a.json",
            "deck/b.json",
            "transfer/questions.json",
            "triplets/a.json",
            "triplets/b.json",
        ]
    }
    credits = []
    unresolved = []
    counts = Counter()
    for f in paths:
        cfg = read(f / "config.json")
        rows = suites[cfg["suite"]]
        batch(f, cfg, rows)
        for row, r in zip(
            rows, map(json.loads, (f / "raw.jsonl").read_bytes().splitlines()), strict=True
        ):
            end = r["done"].split()[5]
            first = equivalent(row, r["answer"], end)[0]
            ok, why = review(row, r["answer"], end)
            if first == ok and why != "format":
                continue
            record = dict(
                run=f.relative_to(root).as_posix(),
                id=row["id"],
                answer=r["answer"],
                expected=row["expected"],
                reason=why,
            )
            if first != ok:
                require(ok, "unexpected removed credit")
                counts[why] += 1
                credits.append(record)
            else:
                unresolved.append(record)
    return dict(additional=credits, by_reason=dict(counts), unresolved=unresolved)


if __name__ == "__main__":
    from wsp_report import records

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    result = corrections(a.root, records(a.root))
    write(a.out, result)
    print(result["by_reason"])
