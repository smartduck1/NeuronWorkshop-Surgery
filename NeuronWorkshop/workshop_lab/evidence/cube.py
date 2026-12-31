"""Explain a complete switch experiment with paired baseline and joint controls.

For historical compatibility the first label is the low bit of each integer
mask. Use word(mask,n) to convert to the left-to-right Campaign convention.
"""

from __future__ import annotations
import math
from workshop_core.common import require, name_ok, as_int

NAMES = ("core", "gate", "coda")
ORDER = ["0", "null", "5", "2", "7", "full", "4", "3", "6", "1"]


def names_for(length, names=None):
    """Infer a full binary design width. Preserve the original three names for eight corners."""
    require(
        type(length) is int and length >= 2 and length & (length - 1) == 0,
        "Need a power-of-two experiment",
    )
    width = length.bit_length() - 1
    if names is None:
        names = NAMES if width == 3 else [f"group {i + 1}" for i in range(width)]
    require(
        type(names) in (list, tuple)
        and len(names) == width
        and len(set(names)) == width
        and all(name_ok(x) != "baseline" and " + " not in x for x in names),
        "Name each distinct switch once",
    )
    return tuple(names)


def label(n, names=NAMES):
    as_int(n, "mask", 0, (1 << len(names)) - 1)
    return " + ".join(name for j, name in enumerate(names) if n >> j & 1) or "baseline"


def word(mask, width):
    """Convert an integer mask to a Campaign string in label order."""
    as_int(width, "number of groups", 1, 4096)
    as_int(mask, "mask", 0, (1 << width) - 1)
    return format(mask, f"0{width}b")[::-1]


def masks(n):
    """All submasks of an integer mask."""
    as_int(n, "mask")
    require(n.bit_count() <= 20, "Choose a smaller subset")
    v = n
    out = [v]
    while v:
        v = (v - 1) & n
        out.append(v)
    return out[::-1]


def _prior(flags, width):
    """OR flags over all strict subsets in O(width * 2**width)."""
    total = list(flags)
    proper = [0] * len(total)
    for i in range(width):
        bit = 1 << i
        for j in range(len(total)):
            if j & bit:
                proper[j] |= total[j ^ bit]
                total[j] |= total[j ^ bit]
    return proper


def effects(vals, names=None):
    """Compute Möbius coefficients, Shapley credit, minimal flips and observed reversals."""
    n = len(vals)
    names = names_for(n, names)
    width = len(names)
    require(
        n <= 1 << 16 and all(math.isfinite(v) for v in vals),
        "Use a finite complete design up to 16 groups, or sparse credit bounds",
    )
    delta = [int(x) if type(x) is bool else x for x in vals]
    for i in range(width):
        bit = 1 << i
        for k in range(n):
            if k & bit:
                delta[k] -= delta[k ^ bit]
    credit = {
        key: math.fsum(delta[k] / k.bit_count() for k in range(1, n) if k & 1 << i)
        for i, key in enumerate(names)
    }
    require(
        math.isclose(
            math.fsum(credit.values()), float(vals[-1]) - float(vals[0]), abs_tol=1.0e-9
        ),
        "Credit mismatch",
    )
    changed = [int(v != vals[0]) for v in vals]
    prior = _prior(changed, width)
    minimal = [label(k, names) for k in range(1, n) if changed[k] and not prior[k]]
    edges = []
    for child in range(n):
        for i in reversed(range(width)):
            bit = 1 << i
            parent = child ^ bit
            if child & bit and vals[child] != vals[parent]:
                edges.append(
                    dict(
                        parent=parent,
                        child=child,
                        step=names[i],
                        effect=float(vals[child]) - float(vals[parent]),
                    )
                )
    return dict(
        values=list(vals),
        interactions={label(i, names): x for i, x in enumerate(delta) if i and x},
        shapley=credit,
        minimal=minimal,
        edges=edges,
    )


def report(panel, runs, *, names=None):
    """Measure all corners and require a repeated baseline and full model under null and full."""
    n = len(runs) - 2
    names = names_for(n, names)
    require(
        n <= 1 << 14 and set(runs) == {"null", "full", *map(str, range(n))},
        "Missing corner or control",
    )
    ids = [c["id"] for c in panel]
    require(
        ids
        and len(set(ids)) == len(ids)
        and all(set(r) == set(ids) for r in runs.values()),
        "Unmatched observations",
    )
    require(
        all(
            type(r["ok"]) in (int, bool) and r["ok"] in (0, 1)
            for run in runs.values()
            for r in run.values()
        ),
        "Binary grades required",
    )

    def compare(x, y):
        return {
            m: [k for k in ids if runs[x][k][m] != runs[y][k][m]]
            for m in ("answer", "ok")
        }

    controls = {"baseline": compare("0", "null"), "full": compare(str(n - 1), "full")}
    cases = []
    for c in panel:
        k = c["id"]
        y = [int(runs[str(i)][k]["ok"]) for i in range(n)]
        cases.append(
            {
                **c,
                **effects(y, names),
                "answers": {s: r[k]["answer"] for s, r in runs.items()},
                "suspect": any(k in v["ok"] for v in controls.values()),
            }
        )
    bits = [
        sum(int(c["values"][i]) << k for k, c in enumerate(cases)) for i in range(n)
    ]
    scores = [v.bit_count() for v in bits]
    corners = [
        dict(
            mask=i,
            label=label(i, names),
            score=scores[i],
            wins=[c["id"] for c in cases if c["values"][i] > c["values"][0]],
            losses=[c["id"] for c in cases if c["values"][i] < c["values"][0]],
        )
        for i in range(n)
    ]
    # Drop duplicate bitsets before the dominance pass, retain all exact ties.
    retained = set()
    for val in sorted(set(bits), key=int.bit_count, reverse=True):
        if not any(val | v == v for v in retained):
            retained.add(val)
    frontier = [i for i, m in enumerate(bits) if m in retained]
    return dict(
        panel="development diagnostics",
        decision="research only",
        controls=controls,
        cases=cases,
        corners=corners,
        frontier=frontier,
        aggregate=effects(scores, names),
        names=list(names),
        present=list(range(n)),
        control_clean=not any(v["ok"] for v in controls.values()),
    )


__all__ = ["label", "masks", "word", "effects", "report", "names_for"]
