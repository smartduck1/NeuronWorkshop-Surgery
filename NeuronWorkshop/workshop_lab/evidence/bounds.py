"""Bound fractional credit and minimal flips without enumerating completions."""

from __future__ import annotations
from workshop_core.common import require
from workshop_core.credit import binary_bounds
from .cube import word, names_for, label, _prior


def bounds(grades, names=None):
    """Use integer masks in list order. Supply None for each missing observation."""
    names = names_for(len(grades), names)
    n = len(names)
    require(
        n <= 18
        and all(v is None or type(v) in (int, bool) and v in (0, 1) for v in grades),
        "Use binary grades or nulls in a design of at most 18 groups",
    )
    seen = {word(i, n): x for i, x in enumerate(grades) if x is not None}
    credit = binary_bounds(names, seen)
    info = {x["name"]: [x["low"], x["high"]] for x in credit["groups"]}
    prior = _prior([4 if v is None else 1 << int(v) for v in grades], n)
    consistent = []
    possible = []
    edges = []
    for child, value in enumerate(grades):
        if not child:
            continue
        # Every proper submask must admit the baseline grade. A known opposite
        # blocks that baseline, while missing subsets can take either value.
        for base in (0, 1):
            if (
                grades[0] not in (None, base)
                or value == base
                or prior[child] & (1 << (1 - base))
            ):
                continue
            tag = label(child, names)
            possible.append(tag)
            if value is not None and prior[child] == 1 << base:
                consistent.append(tag)
            break
        if value is None:
            continue
        for j in reversed(range(n)):
            parent = child ^ (1 << j)
            if (
                parent < child
                and grades[parent] is not None
                and value != grades[parent]
            ):
                edges.append(
                    dict(
                        parent=parent,
                        child=child,
                        step=names[j],
                        effect=int(value) - int(grades[parent]),
                    )
                )
    missing = len(grades) - len(seen)
    return dict(
        credits=info,
        observed=edges,
        always_minimal=sorted(consistent),
        possible_minimal=sorted(possible),
        completions=1 << missing if missing <= 4096 else "2^" + str(missing),
    )


__all__ = ["bounds"]
