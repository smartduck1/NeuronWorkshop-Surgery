"""Grade completed integer responses without consulting the reference length."""

from __future__ import annotations
from decimal import Decimal, InvalidOperation
import re
from .graft import _require

_WHOLE = re.compile(r"[+-]?[0-9]+")
_SCALAR = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?")
_WRAPPER = re.compile(
    r"(?:the answer is|answer|result|it is|it['’]s)(?:\s+|:\s*)(.+)", re.IGNORECASE
)


def number(text):
    """Parse a single unambiguous decimal. No expression evaluation or substring matches.

    Exclude units, thousands separators, fractions, incomplete sentences and
    alternate answers. Unknown formats require review even if a correct digit
    string appears inside. Keep format compliance separate from numeric value.
    """
    _require(type(text) is str, "need original decoded text")
    if len(text) > 512:
        return None
    s = text.strip().replace("−", "-")
    wrapper = _WRAPPER.fullmatch(s)
    raw = wrapper[1].strip() if wrapper else s
    if raw.endswith("."):
        raw = raw[:-1]
    if not _SCALAR.fullmatch(raw):
        return None
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def integer_grade(text, expected, finish):
    """Use 'stop' only for a real end token. 'length' means unresolved."""
    _require(
        type(text) is str
        and type(finish) is str
        and finish in ("stop", "length", "error")
        and type(expected) in (str, int),
        "invalid integer item",
    )
    if type(expected) is int:
        _require(expected.bit_length() <= 840, "integer too large")
    ref = str(expected)
    _require(len(ref) <= 256 and _WHOLE.fullmatch(ref), "need an integer reference")
    if finish != "stop":
        return dict(ok=None, exact=False, only_integer=False, reason=finish)
    parsed = number(text)
    if parsed is None:
        return dict(ok=None, exact=False, only_integer=False, reason="ambiguous or unsupported")
    yes = parsed == Decimal(ref)
    return dict(
        ok=yes,
        exact=text.strip() == ref,
        only_integer=bool(_WHOLE.fullmatch(text.strip())),
        reason="same value" if yes else "different value",
    )


def finish_tokens(tokens, stops, *, limit=None):
    """Keep everything until the first observed end. No reference is an input."""
    _require(
        isinstance(tokens, (list, tuple))
        and isinstance(stops, (list, tuple, set))
        and stops
        and all(type(i) is int and i >= 0 for i in (*tokens, *stops))
        and (limit is None or type(limit) is int and limit > 0),
        "invalid token record",
    )
    for i, t in enumerate(tokens[:limit]):
        if t in stops:
            return list(tokens[:i]), "stop"
    return list(tokens[:limit]), "length"


def summarize(answers):
    """Every question counts. Unsupported or truncated answers never earn a win."""
    _require(
        type(answers) is list
        and answers
        and all(
            type(v) is dict
            and type(v["exact"]) is bool
            and type(v["only_integer"]) is bool
            and (v["ok"] is None or type(v["ok"]) is bool)
            and (not v["exact"] or v["ok"] is True)
            for v in answers
        ),
        "invalid grades",
    )
    return dict(
        total=len(answers),
        same=sum(v["ok"] is True for v in answers),
        exact=sum(v["exact"] for v in answers),
        compliant=sum(v["only_integer"] and v["ok"] is True for v in answers),
        unresolved=sum(v["ok"] is None for v in answers),
        incorrect=sum(v["ok"] is False for v in answers),
    )
