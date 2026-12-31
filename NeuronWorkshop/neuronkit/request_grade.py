"""Grade explicit response contracts independently of the model's activation.

Use only after generation. Distinguish a correct alternate representation,
a definite mismatch and an unresolved response. A missing end token cannot
earn a pass. No generated response is run as Python or used in a prompt.
The selected contracts cover only a subset of possible instructions.
"""

from __future__ import annotations
import json, re
from fractions import Fraction
from decimal import Decimal, InvalidOperation
from .object_store import require
from .numbers import number

_RAW = re.compile(r"[+-]?[0-9]+")
_DEC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
CONTRACTS = (
    "copy",
    "integer",
    "object",
    "yes_no",
    "acknowledge",
    "roman",
    "dollars",
    "fraction",
    "commas",
)


def _roman(k):
    seq = (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    )
    out = []
    for value, letter in seq:
        n, k = divmod(k, value)
        out.append(letter * n)
    return "".join(out)


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("ambiguous object")
    return dict(pairs)


def _money(t):
    x = t.strip()
    if x.upper().startswith("USD "):
        x = x[4:].strip()
    if x.lower().endswith(" dollars"):
        x = x[:-8].strip()
    if x.startswith("-$"):
        x = "-" + x[2:].lstrip()
    if x.startswith("$"):
        x = x[1:].lstrip()
    if _DEC.fullmatch(x):
        return Decimal(x)
    return None


def score(text, contract, expected, finish):
    """Return True, False, or None. Supply the reference integer yourself.

    copy takes the unchanged formula, yes_no a Boolean, acknowledge a
    short fixed word. dollars takes the expected integer number of cents.
    object accepts one JSON key with a numeric or plain integer string
    value. Roman numerals are checked only for positive numbers <=3999.
    """
    require(
        type(text) is str and contract in CONTRACTS and finish in ("stop", "length", "error"),
        "missing text, contract or stop reason",
    )
    if contract == "yes_no":
        require(type(expected) is bool, "expected Boolean")
    elif contract in ("copy", "acknowledge"):
        require(type(expected) is str and 0 < len(expected.strip()) <= 256, "missing expected text")
    else:
        require(
            type(expected) is int and expected.bit_length() <= 512, "expected a bounded integer"
        )
    if finish != "stop" or len(text) > 512:
        return None
    t = text.strip().replace("−", "-")
    if contract == "roman" and not 1 <= expected <= 3999:
        return None
    if not t:
        return False
    if contract == "copy":

        def clean(s):
            return re.findall(r"[0-9]+|[^\s]", s.replace("−", "-").replace("×", "*"))

        return clean(t) == clean(expected)
    if contract == "yes_no":
        w = t.casefold()
        if w.endswith((".", "!")):
            w = w[:-1]
        return w == ("yes" if expected else "no")
    if contract == "acknowledge":
        return t.casefold() == expected.strip().casefold()
    if contract == "roman":
        return t.upper() == _roman(expected)
    if contract == "dollars":
        p = _money(t)
        if p is not None:
            return Fraction(p) == Fraction(expected, 100)
        return None
    if contract == "integer":
        if _RAW.fullmatch(t):
            return int(t) == expected
        # The request requires just a number. Preserve correct alternative
        # numeric spellings for review if the formatting could be material.
        p = number(t)
        if p is not None and p != expected:
            return False
        return None
    if contract == "object":
        try:
            v = json.loads(text, parse_float=Decimal, parse_int=Decimal, object_pairs_hook=_unique)
        except (ValueError, InvalidOperation, RecursionError):
            return False
        if type(v) is not dict or not v:
            return False
        if len(v) != 1:
            return None
        a = next(iter(v.values()))
        if type(a) is Decimal:
            return a.is_finite() and a == expected
        if type(a) is str and _RAW.fullmatch(a):
            return int(a) == expected
        return None if type(a) in (list, dict) else False
    if contract == "commas":
        exact = ("-" if expected < 0 else "") + ",".join(str(abs(expected)))
        reduced = re.sub(r"\s*,\s*", ",", t)
        if reduced == exact:
            return True
        if "," in reduced and reduced == format(expected, ","):
            return None
        return False
    if contract == "fraction":
        m = re.fullmatch(r"([+-]?[0-9]+)\s*/\s*([+-]?[0-9]+)", t)
        if not m:
            return False if _RAW.fullmatch(t) else None
        a, b = map(int, m.groups())
        return b != 0 and a == b * expected


def compare(rows, earlier, later):
    """Grade aligned [(contract,expected)] and two [(text,finish)] lists.

    Index zero means unresolved, one means failed, two means passed. The
    transition matrix includes unchanged failures and unresolved outputs.
    """
    require(len(rows) == len(earlier) == len(later) > 0, "unaligned response panels")
    tables = {}
    for (kind, y), a, b in zip(rows, earlier, later, strict=True):
        require(
            kind in CONTRACTS and all(type(v) in (tuple, list) and len(v) == 2 for v in (a, b)),
            "bad contract or response pair",
        )
        j, k = [(None, False, True).index(score(t, kind, y, f)) for t, f in (a, b)]
        for key in (kind, "all"):
            data = tables.setdefault(
                key,
                dict(transitions=[[0] * 3 for _ in range(3)], changed=0, changed_both_correct=0),
            )
            data["transitions"][j][k] += 1
            change = tuple(a) != tuple(b)
            data["changed"] += int(change)
            data["changed_both_correct"] += int(change and j == k == 2)
    return tables
