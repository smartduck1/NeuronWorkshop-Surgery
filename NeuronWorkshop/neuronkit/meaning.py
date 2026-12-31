"""Conservative grading of short direction continuations. Does not take the desired answer."""

import re
import unicodedata

_DIRECTION = r"(?:left|right)(?:ward|wards)?"
_NAME = r"[^\W\d_]+"
_KEYS = {
    "left",
    "right",
    "leftward",
    "rightward",
    "leftwards",
    "rightwards",
    "first",
    "second",
    "it",
    "that",
    "the",
    "same",
    "either",
    "or",
    "not",
    "never",
    "no",
    "unknown",
    "none",
}
_DISPUTE = re.compile(
    r"\b(?:not|never|no|neither|either|nor|but|or|maybe|perhaps|possibly|actually|rather|"
    r"except|unknown|unless|unsure|uncertain|opposite|reverse|incorrect|wrong|first|second|"
    r"correction|meant|mistake|wait|sorry|instead|guess)\b|n['’]t\b|\?"
)


def _fold(text):
    return (
        unicodedata.normalize("NFC", text)
        .casefold()
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def direction_reference(text, bindings):
    """Resolve an explicit direction or a unique possessive reference to a named participant.
    bindings maps the names in the premise to left and right. Ambiguous cases remain ungraded.
    """
    if (
        not isinstance(text, str)
        or not isinstance(bindings, dict)
        or not bindings
        or any(
            not isinstance(k, str)
            or not k.isalpha()
            or _fold(k) in _KEYS
            or v not in ["left", "right"]
            for k, v in bindings.items()
        )
    ):
        raise ValueError("supply names and their stated directions")
    names = {_fold(k): v for k, v in bindings.items()}
    if len(names) != len(bindings):
        raise ValueError("ambiguous names")
    s = _fold(text.strip())
    if _DISPUTE.search(s):
        return dict(answer=None, source="ambiguous")
    # Only an explicitly quoted first command may be followed by a distinct
    # next instruction. A comma alone cannot hide a correction.
    lead = re.fullmatch(rf'"([^"]+)"\s*,\s*(?:and\s+)?then\s+(?:turn\s+)?{_DIRECTION}[.!]?', s)
    if lead:
        s = lead.group(1)
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    s = s.strip().rstrip(".!").strip()
    if re.search(r"[.!;,\n/]", s):
        return dict(answer=None, source="ambiguous")
    s = re.sub(r"^(?:it['’]s|it is|the answer is|the direction is)\s+", "", s)
    direct = set(re.findall(r"\b(left|right)(?:ward|wards)?\b", s))
    links = re.findall(rf"\b({_NAME})'s\b|\bsame as (?:the )?({_NAME})\b", s)
    mentioned = {a or b for a, b in links}
    if any(w not in names for w in mentioned):
        return dict(answer=None, source="unknown")
    referenced = {names[w] for w in mentioned}
    votes = direct | referenced
    if len(votes) != 1:
        return dict(answer=None, source="conflict" if votes else "unresolved")
    # Bare words such as "left" can also be verbs. Restrict this tiny
    # evaluator to explicit turns, directions and named relationships.
    verb = r"(?:(?:turn|go|heading|head|move|moves|turns|going|facing|points|pointing|towards?|on|to)\s+)?"
    phrase = rf"{verb}(?:(?:a|the|to the)\s+)?{_DIRECTION}(?:\s+(?:side|turn|direction))?"
    reference = rf"(?:the\s+)?(?:(?:same as (?:the )?{_NAME})|(?:{_NAME}'s(?:\s+(?:own\s+)?(?:{phrase}|direction|way|turn|side))?))"
    if not re.fullmatch(rf"(?:{phrase}|{reference})", s):
        return dict(answer=None, source="unresolved")
    return dict(
        answer=votes.pop(),
        source="both" if direct and referenced else "reference" if referenced else "direction",
    )
