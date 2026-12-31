"""Find token locations changed by a controlled change in one input factor.

Only use this on calibration examples. No word list, token ID, answer label
or span metadata is needed by an installed projection.
"""

from __future__ import annotations
from dataclasses import dataclass
from .graft import _require


def changed(left, right):
    """Smallest contiguous input spans after removing common ends. Repeated tokens can be ambiguous."""
    a, b = tuple(left), tuple(right)
    _require(all(type(v) is int and v >= 0 for v in a + b), "expected nonnegative token IDs")
    start = 0
    limit = min(len(a), len(b))
    while start < limit and a[start] == b[start]:
        start += 1
    end = 0
    while end < limit - start and a[-1 - end] == b[-1 - end]:
        end += 1
    return (start, len(a) - end), (start, len(b) - end)


@dataclass(frozen=True)
class Location:
    case: int
    feature: int
    partner: int
    start: int
    stop: int
    signed: int


def locate(sequences, factors, groups, *, max_length=8, allow_gaps=False):
    """Require a factorial binary contrast in every group.

    Each feature bit has a unique counterpart sharing all other features.
    Gaps, overlapping spans or distant edits can indicate a bad template.
    Prefer rejecting the whole design to silently dropping such examples.
    """
    seq = list(map(tuple, sequences))
    labels = list(map(tuple, factors))
    tags = list(groups)
    _require(
        len(seq) == len(labels) == len(tags) > 0
        and type(max_length) is int
        and max_length > 0
        and type(allow_gaps) is bool
        and len(labels[0]) > 0
        and all(
            len(y) == len(labels[0]) and all(type(v) is int and v in (0, 1) for v in y)
            for y in labels
        )
        and all(type(k) in (int, str) for k in tags),
        "invalid grouping or binary inputs",
    )
    panel = {(g, y): i for i, (g, y) in enumerate(zip(tags, labels))}
    _require(len(panel) == len(seq), "duplicate design cell")
    rows = []
    for i, (y, g) in enumerate(zip(labels, tags)):
        used = set()
        for j, z in enumerate(y):
            target = y[:j] + (1 - z,) + y[j + 1 :]
            _require((g, target) in panel, "missing partner")
            p = panel[g, target]
            (a, b), (c, d) = changed(seq[i], seq[p])
            _require(
                (b > a or d > c)
                and (allow_gaps or b > a and d > c)
                and max(b - a, d - c) <= max_length,
                "absent or non-local contrast",
            )
            tokens = range(a, b)
            _require(used.isdisjoint(tokens), "two features modify the same tokens")
            used.update(tokens)
            rows.append(Location(i, j, p, a, b, z * 2 - 1))
    return rows


def supervision(sequences, factors, groups, *, max_length=8, last=True):
    """Signed roles attached to training token positions, before any padding."""
    seq = list(map(tuple, sequences))
    labels = list(map(tuple, factors))
    _require(type(last) is bool, "expected last token or all tokens")
    pairs = locate(seq, labels, groups, max_length=max_length)
    y = [[[0] * len(labels[i]) for _ in row] for i, row in enumerate(seq)]
    for r in pairs:
        for pos in range(r.stop - 1 if last else r.start, r.stop):
            y[r.case][pos][r.feature] = r.signed
    return y
