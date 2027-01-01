"""Extra proofs for full checkable answers. Report separately from the locked scoring rules."""

import math, re
from wsp_verdict import unwrap


def proof(item, answer, stop="stop"):
    if stop != "stop" or item["kind"] != "int":
        return None
    target = item["expected"]
    prompt = item["prompt"]
    s = unwrap(answer).strip()
    tag = re.fullmatch(r"<answer>\s*([^<>]*)\s*</answer>", s, re.I)
    if tag:
        s = unwrap(tag[1])
    if len(s) > 250:
        return None
    # Require the entire operation, the source values, the right units and a consistent reference.
    if item["group"] == "bytes":
        m = re.fullmatch(r"How many bytes are in (\d+) KiB plus (\d+) bytes\?", prompt)
        v = re.fullmatch(r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\s+bytes?)?\.?", s, re.I)
        if (
            m
            and v
            and int(m[1]) * 1024 + int(m[2]) == target == int(v[1].replace(",", ""))
        ):
            return "verified KiB conversion and grouped decimal"
    if item["group"] == "triple":
        m = re.fullmatch(
            r"How many ordered triples \(a,b,c\) of positive integers satisfy a \+ b \+ c = (\d+)\?",
            prompt,
        )
        v = re.fullmatch(r"C\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(\d+)\.?", s)
        if (
            m
            and v
            and 3 <= int(m[1]) <= 100000
            and int(v[1]) + 1 == int(m[1])
            and int(v[2]) in (2, int(v[1]) - 2)
            and math.comb(int(v[1]), 2) == target == int(v[3])
        ):
            return "verified positive triple count and combination"
    if item["group"] == "tab" and prompt.endswith("Sum only X values."):
        values = [int(z) for z in re.findall(r"\(X,(-?\d+)\)", prompt)]
        rhs = re.fullmatch(
            r"(?:X(?:\s*\+\s*X)*\s*=\s*)?((?:-?\d+|\(-?\d+\))(?:\s*\+\s*(?:-?\d+|\(-?\d+\)))+)\s*=\s*(-?\d+)\.?",
            s,
        )
        if (
            rhs
            and values
            and ("X" not in s or s.count("X") == len(values))
            and list(map(int, re.findall(r"-?\d+", rhs[1]))) == values
            and sum(values) == target == int(rhs[2])
        ):
            return "verified all signed column values"
    return None


def reviewed(item, row):
    return bool(row["ok"] or proof(item, row["answer"], row["stop"]))
