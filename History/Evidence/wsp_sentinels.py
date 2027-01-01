"""Minimize an early-warning panel while preserving every observed direction along every edit edge."""

import argparse
from itertools import combinations
from pathlib import Path

from wsp_deck import write
from wsp_lineage import active_edges
from wsp_verdict import read, require


def signs(values):
    require(len(values) == 8 and all(x in (0, 1) for x in values), "expected eight binary grades")
    return {
        i + ">" + j + ("+" if values[int(j)] else "-")
        for i, j in active_edges()
        if values[int(i)] != values[int(j)]
    }


def minimum(coverage, required=()):
    """Exact set cover for small panels. Give precedence to protected items. Tie-break by ID."""
    require(
        len(coverage) <= 22 and set(required) <= coverage.keys(),
        "use at most 22 items and valid guard IDs",
    )
    target = set().union(*coverage.values())
    ids = sorted(set(coverage) - set(required))
    must = set().union(*(coverage[k] for k in required))
    missing = target - must
    bits = {v: 1 << i for i, v in enumerate(sorted(missing))}
    full = (1 << len(missing)) - 1
    masks = {k: sum(bits[x] for x in coverage[k] & missing) for k in ids}
    useful = [k for k in ids if masks[k]]
    for size in range(len(useful) + 1):
        for selected in combinations(useful, size):
            got = 0
            for k in selected:
                got |= masks[k]
            if got == full:
                return sorted(set(required) | set(selected))
    raise ValueError("uncoverable")


def design(cube, required=()):
    rows = cube["cases"]
    require(len({x["id"] for x in rows}) == len(rows), "duplicate case")
    require(
        not any(x.get("suspect") for x in rows),
        "control mismatch. Repeat this panel before minimizing.",
    )
    cover = {c["id"]: signs(c["values"]) for c in rows}
    panel = minimum(cover, required)
    witnesses = {
        s: sorted(k for k in panel if s in cover[k]) for s in sorted(set().union(*cover.values()))
    }
    indistinguishable = [
        [i, j]
        for i, j in combinations(range(8), 2)
        if all(c["values"][i] == c["values"][j] for c in rows if c["id"] in panel)
    ]
    return dict(
        selected=panel,
        required=sorted(set(required)),
        before=len(rows),
        observed_signs=len(witnesses),
        witnesses=witnesses,
        indistinguishable=indistinguishable,
        warning="Fitted to observed pass/fail transitions. Run before the full suite to catch known problems cheaply. It cannot rule out new regressions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cube", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--guard", nargs="*", default=[])
    a = p.parse_args()
    result = design(read(a.cube), a.guard)
    rows = read(a.panel)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "coverage.json", result)
    write(a.out / "prompts.json", [c for c in rows if c["id"] in result["selected"]])
    print(result["selected"])
