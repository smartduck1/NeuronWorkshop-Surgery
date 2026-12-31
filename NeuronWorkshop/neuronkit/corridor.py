"""Find stable edits across layouts, each with disjoint success windows.

A trial survives a strength only if it passes on every layout throughout
a symmetric integer-grid neighbourhood. We keep a previous win on ANY
layout as an obligation on ALL of them. We can also require individual
decisions inside incomplete cases. If there is no such point, return
a short checkable cover of why every strength was vetoed.
"""

from __future__ import annotations

from .curves import Scan, _combine
from .regions import _both, _inside
from .object_store import require


def _check(t):
    require(
        isinstance(t, Scan)
        and type(t.steps) is int
        and t.steps > 0
        and type(t.groups) is tuple
        and t.groups
        and all(type(k) is int for k in t.groups)
        and t.groups == tuple(sorted(set(t.groups)))
        and all(type(v) is tuple and len(v) == len(t.groups) for v in (t.runs, t.must, t.before))
        and all(type(v) is bool for v in t.must + t.before),
        "invalid scan",
    )
    for row in t.runs:
        require(
            type(row) is tuple
            and all(
                type(p) is tuple
                and len(p) == 2
                and all(type(j) is int for j in p)
                and 0 <= p[0] <= p[1] <= t.steps
                for p in row
            )
            and _combine(row) == row,
            "need canonical inclusive integer ranges",
        )


def _miss(parts, start, stop):
    cursor = start
    for a, b in parts:
        if cursor < a:
            yield cursor, a - 1
        cursor = b + 1
    if cursor <= stop:
        yield cursor, stop


def _cover(reasons, start, stop):
    """Minimum number of single contiguous veto pieces. Not minimum distinct cases."""
    pieces = sorted(
        (a, -b, kind, key)
        for (kind, key), ranges in reasons.items()
        for a, b in _miss(ranges, start, stop)
    )
    i = 0
    proof = []
    cursor = start
    while cursor <= stop:
        take = None
        end = cursor - 1
        while i < len(pieces) and pieces[i][0] <= cursor:
            a, minus, kind, key = pieces[i]
            if -minus > end:
                take = dict(first=a, last=-minus, kind=kind, id=key)
                end = -minus
            i += 1
        require(take is not None, "uncovered veto")
        proof.append(take)
        cursor = end + 1
    return proof


def _join(where, key, row):
    where[key] = _both(where[key], row) if key in where else row


def _best(cases, guards, start, stop):
    # Distinct case membership, not just totals, must hold on the whole span.
    events = {start: [0, 0], stop + 1: [0, 0]}
    for c, coll in enumerate((cases, guards)):
        for ranges in coll.values():
            for a, b in ranges:
                events.setdefault(a, [0, 0])[c] += 1
                events.setdefault(b + 1, [0, 0])[c] -= 1
    yes = kept = safe = 0
    closest = reckless = None
    edge = start
    for p, (gained, found) in sorted(events.items()):
        if edge < p:
            missing = len(guards) - kept
            if missing == 0:
                safe += p - edge
            a = (-missing, yes, p - edge, -edge)
            b = (yes, -missing, p - edge, -edge)
            closest = a if closest is None else max(a, closest)
            reckless = b if reckless is None else max(b, reckless)
        edge = p
        yes += gained
        kept += found
    require(yes == kept == 0, "sweep failed")
    return safe, closest, reckless


def select(layouts, *, groups=None, radius=0, required=(), protect_rows=False):
    """Combine matching Scan objects from different executions of ONE edit.

    Row IDs must identify the same decisions across executions. A group
    is a complete case. Its rows must all pass together. By default keep
    any formerly complete case and any supplied required case. For row
    scans with a separate groups vector the scan.must flags are enforced
    as extra row constraints when protect_rows is true. For case scans
    (groups omitted) scan.must always adds mandatory cases. With explicit
    grouping, pass any additional case obligations in required.

    The caller must independently ensure equal endpoint semantics, row
    alignment and calibration-only data. A returned index is a proposal.
    Discrete numerical estimates cannot guarantee actual storage or
    inference. When blocked, diagnostics identify losses for inspection
    only. No weakened candidate is returned.
    """
    require(
        isinstance(layouts, dict)
        and layouts
        and all(type(k) is str and k.strip() for k in layouts)
        and type(protect_rows) is bool,
        "supply named scans",
    )
    for scan in layouts.values():
        _check(scan)
    ref = next(iter(layouts.values()))
    steps = ref.steps
    rows = ref.groups
    require(
        all(t.steps == steps and t.groups == rows for t in layouts.values())
        and type(radius) is int
        and 0 <= 2 * radius <= steps,
        "incompatible grids or radius",
    )
    labels = rows if groups is None else tuple(groups)
    require(len(labels) == len(rows) and all(type(k) is int for k in labels), "bad group labels")
    cases = sorted(set(labels))
    extra = tuple(required)
    require(all(type(i) is int for i in extra) and set(extra) <= set(cases), "unknown obligation")
    forced = set(extra)
    before = []
    chosen_rows = set()
    ranges = {}
    for t in layouts.values():
        old = {}
        for k, i, r, good, must in zip(labels, rows, t.runs, t.before, t.must, strict=True):
            old[k] = old.get(k, True) and good
            if groups is None and must:
                forced.add(k)
            if protect_rows and (must or good):
                chosen_rows.add(i)
            _join(ranges, i, r)
        before.append({k for k in old if old[k]})
    any_old = set.union(*before)
    every_old = set.intersection(*before)
    mandatory = forced | any_old
    # Erosion implements "passes at every point within radius" exactly
    # on this grid. Truncate the domain so the window is never clipped.
    slots = {
        i: tuple((a + radius, b - radius) for a, b in row if b - a >= 2 * radius)
        for i, row in ranges.items()
    }
    merged = {}
    for i, k in zip(rows, labels, strict=True):
        _join(merged, k, slots[i])
    guards = {("case", k): merged[k] for k in mandatory}
    guards.update({("row", i): slots[i] for i in chosen_rows})
    safe, near, free = _best(merged, guards, radius, steps - radius)

    def inspect(entry):
        loss, wins, width, edge = entry
        p = -edge + (width - 1) // 2
        success = {k for k, r in merged.items() if _inside(r, p)}
        failed = sorted(k for k in chosen_rows if not _inside(slots[k], p))
        require(
            len(success) == wins and len(mandatory - success) + len(failed) == -loss,
            "corridor membership mismatch",
        )
        return dict(
            index=p,
            strength=p / steps,
            span=[-edge, -edge + width - 1],
            protected_window=[p - radius, p + radius],
            successes=wins,
            new=sorted(success - any_old),
            stabilized=sorted((any_old - every_old) & success),
            lost=sorted(any_old - success),
            missing=sorted(mandatory - success),
            missing_rows=failed,
        )

    result = dict(
        steps=steps,
        radius=radius,
        layouts=list(layouts),
        count=len(cases),
        before_any=len(any_old),
        before_all=len(every_old),
        required=len(mandatory),
        required_rows=len(chosen_rows),
        eligible=safe,
        unrestricted=inspect((free[1], free[0], *free[2:])),
        replay_required=True,
    )
    if not safe:
        return dict(
            result,
            status="blocked",
            closest=inspect(near),
            cover=_cover(guards, radius, steps - radius),
            selection=None,
        )
    return dict(result, status="candidate", selection=inspect(near))
