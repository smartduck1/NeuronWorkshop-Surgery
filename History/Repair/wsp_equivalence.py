"""A second, constrained semantic grader. Keep the preregistered scores alongside it."""

import argparse
import math
import re
from pathlib import Path

from wsp_verdict import analyse, deck_data, gate, grade, load_family, unwrap, write

UNITS = {
    "lcm": r"s|sec(?:ond)?s?",
    "walk": r"m|meters?|metres?",
    "clock": r"min(?:ute)?s?",
    "leap": r"days?",
    "hand": r"handshakes?",
    "queue": r"people|persons?",
    "units": r"bytes?",
    "lock": r"pins?",
    "digits": r"numbers?",
    "pigeons": r"socks?",
    "tiling": r"tilings?",
    "rect": r"rectangles?",
    "stars": r"triples?",
    "pairs": r"outcomes?",
    "binary": r"(?:bit )?strings?",
}


def equivalent(case, answer, stop="stop"):
    ok, kind = grade(case, answer, stop)
    if kind != "format":
        return ok, kind
    s = unwrap(answer).rstrip().removesuffix(".")
    group = case["group"]
    m = re.fullmatch(r"<answer>\s*([^<>]+?)\s*</answer>", s, re.I)
    if m and grade(case, m[1])[0]:
        return True, "single answer field"
    if group == "shift" and case["kind"] == "word":
        src = re.search(r"letter of ([A-Z]+) forward two", case["prompt"])
        if src:
            shifted = "".join(chr((ord(c) - 65 + 2) % 26 + 65) for c in src[1])
            proof = r"\s*,\s*".join(a + r"\s*(?:→|->)\s*" + b for a, b in zip(src[1], shifted))
            m = re.fullmatch(proof + r"\s+([^\r\n]+)", s, re.I)
            if m and shifted == case["expected"] and grade(case, m[1])[0]:
                return True, "verified letter mapping"
    if case["kind"] not in ("int", "decimal"):
        return ok, kind
    val = r"([+-]?[0-9]+(?:\.[0-9]+)?)"
    if group == "median":
        m = re.fullmatch(
            r"Sorted\s*:\s*([0-9, ]+)\s*(?:→|->)\s*median\s*=\s*\((\d+)\s*\+\s*(\d+)\)\s*/\s*2\s*=\s*"
            + val,
            s,
            re.I,
        )
        if m and re.fullmatch(r"\d+(?:\s*,\s*\d+)+", m[1].strip()):
            want = sorted(map(int, re.findall(r"\d+", case["prompt"])))
            mid = len(want) // 2
            if (
                len(want) >= 2
                and len(want) % 2 == 0
                and list(map(int, m[1].split(","))) == want
                and sorted([int(m[2]), int(m[3])]) == want[mid - 1 : mid + 1]
                and sum(want[mid - 1 : mid + 1]) / 2 == case["expected"]
                and grade(case, m[4])[0]
            ):
                return True, "verified sorted list and midpoint"
    if group in UNITS:
        m = re.fullmatch(val + r"\s*(?:" + UNITS[group] + ")", s, re.I)
        if m and grade(case, m[1])[0]:
            return True, "verified unit"
    if group in {"lcm", "gcd", "arithmetic08"}:
        op = "lcm" if group == "lcm" else "gcd"
        m = re.fullmatch(op + r"\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*" + val, s, re.I)
        if m:
            want = sorted(map(int, re.findall(r"\d+", case["prompt"])[-2:]))
            got = sorted([int(m[1]), int(m[2])])
            f = math.lcm if op == "lcm" else math.gcd
            if got == want and f(*got) == case["expected"] and grade(case, m[3])[0]:
                return True, "verified expression"
    if group == "lcm":
        m = re.fullmatch(r"(\d{1,8})\s*(?:×|\*|x|\\times)\s*(\d{1,8})\s*=\s*" + val, s)
        want = sorted(map(int, re.findall(r"\d+", case["prompt"])[-2:]))
        if (
            m
            and sorted([int(m[1]), int(m[2])]) == want
            and math.prod(want) == math.lcm(*want) == case["expected"]
            and grade(case, m[3])[0]
        ):
            return True, "verified product"
    if group in {"binary", "stars"}:
        m = re.fullmatch(r"C\s*\(\s*(\d{1,3})\s*,\s*2\s*\)\s*=\s*" + val, s, re.I)
        n = int(re.findall(r"\d+", case["prompt"])[-1]) + (-1 if group == "binary" else 2)
        if m and int(m[1]) == n and math.comb(n, 2) == case["expected"] and grade(case, m[2])[0]:
            return True, "verified combination"
    return ok, kind


def regrade(rows, runs):
    by_id = {x["id"]: x for x in rows}
    revised = {}
    changes = []
    for arm, run in runs.items():
        revised[arm] = {}
        for key, r in run.items():
            ok, label = equivalent(
                by_id[key], r["answer"], "length" if r["status"] == "incomplete" else "stop"
            )
            if int(ok) != r["ok"]:
                changes.append(dict(id=key, run=arm, answer=r["answer"], basis=label))
            revised[arm][key] = dict(r, status=label, ok=int(ok))
    return revised, changes


def sensitivity(deck, trials):
    data = deck_data(deck)
    out = {}
    for f in data[0]["families"]:
        runs = load_family(f, trials, data)
        updated, accepted = regrade(data[2], runs)
        raw = analyse(data[2], runs)
        sem = analyse(data[2], updated)
        changed = [
            dict(id=x["id"], strict=x["change"], semantic=y["change"])
            for x, y in zip(raw["cases"], sem["cases"], strict=True)
            if x["change"] != y["change"]
        ]
        out[f] = dict(sem, accepted=accepted, reclassified=changed)
    return gate(out, data[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--trials", type=Path, default=Path("trials"))
    a = p.parse_args()
    obj = sensitivity(a.deck, a.trials)
    write(a.out, obj)
    for k, v in obj.items():
        print(k, v["decision"], len(v["accepted"]), v["reclassified"])
