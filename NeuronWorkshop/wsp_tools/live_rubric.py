"""Frozen whole-answer rules from lab187_repair and lab189_chain, isolated for offline replay."""

import math, re, json, unicodedata
from decimal import Decimal


def unwrap(raw):
    s = unicodedata.normalize("NFC", raw).strip().replace("−", "-")
    for pat in [
        r"\x60{3}(?:json|text|python)?\s*([\s\S]*?)\s*\x60{3}",
        r"\*\*([^*]+)\*\*",
        r"\x60([^\x60]+)\x60",
        r"\$([^$]+)\$",
        r"\\\[\s*([\s\S]+?)\s*\\\]",
        r"\\\(\s*([\s\S]+?)\s*\\\)",
        r"\\boxed\{([^{}]+)\}",
    ]:
        m = re.fullmatch(pat, s, flags=re.I)
        if m:
            s = m[1].strip()
    return s


def grade(case, answer, stop="stop"):
    """Never execute a prediction. Accept whole values only, never substrings or unfinished answers."""
    if stop != "stop":
        return False, "incomplete"
    s = unwrap(answer)
    target = case["expected"]
    kind = case["kind"]
    if kind == "array":
        try:
            seq = json.loads(s)
        except (ValueError, RecursionError):
            return False, "format"
        if type(seq) is not list or not all(type(x) is int for x in seq):
            return False, "format"
        ok = seq == target
    elif kind in ["int", "decimal"]:
        field = re.fullmatch(
            r'\{\s*"(?:answer|content|result)"\s*:\s*("[+-]?[0-9.]+"|[+-]?[0-9.]+)\s*\}',
            s,
        )
        if field:
            s = field[1].strip('"')
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", s):
            return False, "format"
        ok = Decimal(s) == Decimal(str(target))
    elif kind == "word":
        s = s.removesuffix(".").strip()
        if len(s) > 1 and s[0] in "\"'" and s[-1] == s[0]:
            s = s[1:-1]
        if not s.isalpha():
            return False, "format"
        ok = s.casefold() == target.casefold()
    else:
        raise ValueError(kind)
    return ok, ("correct" if ok else "wrong")


UNITS = {
    "lcm": "s|sec(?:ond)?s?",
    "walk": "m|meters?|metres?",
    "clock": "min(?:ute)?s?",
    "leap": "days?",
    "hand": "handshakes?",
    "queue": "people|persons?",
    "units": "bytes?",
    "lock": "pins?",
    "digits": "numbers?",
    "pigeons": "socks?",
    "tiling": "tilings?",
    "rect": "rectangles?",
    "stars": "triples?",
    "pairs": "outcomes?",
    "binary": "(?:bit )?strings?",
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
            proof = r"\s*,\s*".join(
                a + r"\s*(?:→|->)\s*" + b for a, b in zip(src[1], shifted)
            )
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
        n = int(re.findall(r"\d+", case["prompt"])[-1]) + (
            -1 if group == "binary" else 2
        )
        if (
            m
            and int(m[1]) == n
            and math.comb(n, 2) == case["expected"]
            and grade(case, m[2])[0]
        ):
            return True, "verified combination"
    return ok, kind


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
        form = re.fullmatch(
            r"([A-Za-z]\s*(?:→|->)[A-Za-z\s,→>\-]*?)\s*:\s*([^\n:]+)", text
        )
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
            r"A stock of (\d+) items (gains|loses) (\d+) boxes of (\d+) items each\..*",
            prompt,
        )
        proof = re.fullmatch(
            r"(\d+)\s*([+-])\s*\((\d+)\s*[*×]\s*(\d+)\)\s*=\s*(\d+) items", text
        )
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
        m = re.fullmatch(
            r"C\s*\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)\s*=\s*(\d+)", text, re.I
        )
        if m and (xy or letters):
            a, b = (
                map(int, xy.groups())
                if xy
                else (letters[1].count("R"), letters[1].count("U"))
            )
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
        if (
            m
            and nums == [int(x) for x in m[1].split("+")]
            and sum(nums) == int(m[2]) == target
        ):
            return True, "all matching transactions verified"
    return ok, why


def earlier_proof(item, answer, stop="stop"):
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


def full_clock(item, answer, stop):
    """Only verify a complete 24-hour result if the prompt asks for its minute field."""
    if stop != "stop" or item["kind"] != "int":
        return None
    p = item["prompt"]
    if not re.search(r"\bminute(?:s)? (?:field|part|component)\b", p, re.I):
        return None
    if not re.search(r"\bafter\b|\bstart\b.*\btimer\b", p, re.I):
        return None
    if re.search(
        r"\b(before|earlier|subtract|decreas\w*|back|minus|hours?|seconds?)\b|[-−]\s*\d",
        p,
        re.I,
    ):
        return None
    times = re.findall(
        r"(?<![\d:])(\d{1,2}):([0-5]\d)(?:\s*(AM|PM))?(?![\d:])", p, re.I
    )
    durations = re.findall(r"\b(\d{1,6})[ -]minutes?\b", p, re.I)
    if len(times) != 1 or len(durations) != 1 or len(re.findall(r"\d+", p)) != 3:
        return None
    hour, minute, period = times[0]
    h = int(hour)
    if period:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + 12 * (period.casefold() == "pm")
    if not 0 <= h < 24:
        return None
    total = (h * 60 + int(minute) + int(durations[0])) % 1440
    field = re.fullmatch(r"(\d{1,2}):([0-5]\d)\.?", unwrap(answer))
    if (
        field
        and int(field[1]) == total // 60
        and int(field[2]) == item["expected"] == total % 60
    ):
        return "verified full clock time and requested minute field"


def reviewed(item,row):
    """Re-grade a complete output. Ignore cached correctness flags from a different run."""
    from .live_results import mark
    if row.get("stop")!="stop"or not isinstance(row.get("answer"),str):
        return False
    return mark(item,row["answer"],row["stop"])["ok"]is True
