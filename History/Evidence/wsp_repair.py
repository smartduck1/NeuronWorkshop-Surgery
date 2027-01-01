"""Find minimal rollbacks and shortest guard-preserving paths inside a measured checkpoint cube."""

import argparse
import itertools
from collections import deque
from pathlib import Path

from wsp_cube import label
from wsp_verdict import read, require, write


def fit(sets, goals):
    return [i for i, s in enumerate(sets) if goals <= s]


def conflict(sets, goals):
    """An inclusion-minimal inconsistent set, not necessarily the unique or smallest set."""
    if fit(sets, goals):
        return []
    core = set(goals)
    for g in sorted(goals):
        if not fit(sets, core - {g}):
            core.remove(g)
    return sorted(core)


def path(sets, start, target, guards):
    q = deque([[start]])
    seen = {start}
    while q:
        route = q.popleft()
        n = route[-1]
        if n == target:
            return route
        for b in (1, 2, 4):
            k = n ^ b
            if k not in seen and guards <= sets[k]:
                q.append(route + [k])
                seen.add(k)
    return None


def edges(sets, route):
    return [
        dict(
            before=i,
            after=j,
            component=label(i ^ j),
            action="add" if j > i else "undo",
            fixed=sorted(sets[j] - sets[i]),
            lost=sorted(sets[i] - sets[j]),
        )
        for i, j in zip(route, route[1:])
    ]


def trace(sets, key):
    histories = []
    for steps in itertools.permutations((1, 2, 4)):
        route = [0]
        for b in steps:
            route.append(route[-1] | b)
        state = [int(key in sets[n]) for n in route]
        changes = [
            dict(
                step=idx + 1,
                component=label(b),
                before=route[idx],
                after=route[idx + 1],
                kind="fixed" if state[idx + 1] else "lost",
            )
            for idx, b in enumerate(steps)
            if state[idx + 1] != state[idx]
        ]
        histories.append(dict(route=route, correct=state, changes=changes))
    return histories


def repair(result, start=7, targets=None, guards=None):
    rows = result["cases"]
    keys = {c["id"] for c in rows}
    require(
        bool(keys) and len(keys) == len(rows) and start in range(8),
        "invalid start or duplicate question",
    )
    for c in rows:
        require(
            len(c["values"]) == 8 and all(type(v) is int and v in (0, 1) for v in c["values"]),
            "incomplete truth table",
        )
    sets = [{c["id"] for c in rows if c["values"][k]} for k in range(8)]
    guards = set(guards) if guards is not None else sets[start]
    targets = set(targets) if targets is not None else sets[0] - sets[start]
    require(guards <= sets[start] and targets <= keys, "unknown target or already failing guard")
    goals = targets | guards
    eligible = fit(sets, goals)
    candidates = []
    for mask in sorted(eligible, key=lambda m: ((m ^ start).bit_count(), -len(sets[m]), m)):
        route = path(sets, start, mask, guards)
        candidates.append(
            dict(
                mask=mask,
                components=label(mask),
                changed=(mask ^ start).bit_count(),
                recovered=sorted(sets[mask] - sets[start]),
                dropped=sorted(sets[start] - sets[mask]),
                path=route,
                steps=edges(sets, route) if route else None,
            )
        )
    compromises = [
        dict(mask=i, miss=sorted(targets - sets[i]), sacrifices=sorted(guards - sets[i]))
        for i in range(8)
    ]
    compromises = [
        opt
        for opt in compromises
        if not any((sets[opt["mask"]] & goals) < (s & goals) for s in sets)
    ]
    suspects = [c["id"] for c in rows if c.get("suspect")]
    return dict(
        start=start,
        targets=sorted(targets),
        guards=sorted(guards),
        candidates=candidates,
        conflicting_goals=conflict(sets, goals),
        frontier=compromises,
        unreliable=sorted(suspects),
        status="control mismatch" if suspects else "exploratory",
        histories={k: trace(sets, k) for k in sorted(keys)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cube", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, choices=range(8), default=7)
    p.add_argument("--target", nargs="+")
    p.add_argument("--guard", nargs="*")
    a = p.parse_args()
    v = repair(read(a.cube), a.start, a.target, a.guard)
    write(a.out, v)
    print(
        v["status"],
        "targets",
        v["targets"],
        "solutions",
        [x["mask"] for x in v["candidates"]],
        "conflict",
        v["conflicting_goals"],
    )
