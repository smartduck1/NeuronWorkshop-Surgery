"""Minimize an early-warning panel while preserving every observed direction along every edit edge."""
from __future__ import annotations
from itertools import combinations
from workshop_lab.evidence.lineage import active_edges
from .cube import names_for
from workshop_lab.evidence.verdict import require

def signs(values):
    n=len(names_for(len(values)))
    require(all(type(x)in (bool,int)and x in (0,1) for x in values),'expected binary grades')
    return {i + '>' + j + ('+' if values[int(j)] else '-') for i, j in active_edges(n) if values[int(i)] != values[int(j)]}

def minimum(coverage, required=()):
    """Exact set cover for small panels. Give precedence to protected items. Tie-break by ID."""
    require(len(coverage) <= 22 and set(required) <= coverage.keys(), 'use at most 22 items and valid guard IDs')
    target = set().union(*coverage.values())
    ids = sorted(set(coverage) - set(required))
    must = set().union(*(coverage[k] for k in required))
    missing = target - must
    bits = {v: 1 << i for i, v in enumerate(sorted(missing))}
    full = (1 << len(missing)) - 1
    masks = {k: sum((bits[x] for x in coverage[k] & missing)) for k in ids}
    useful = [k for k in ids if masks[k]]
    for size in range(len(useful) + 1):
        for selected in combinations(useful, size):
            got = 0
            for k in selected:
                got |= masks[k]
            if got == full:
                return sorted(set(required) | set(selected))
    raise ValueError('uncoverable')

def design(cube, required=()):
    rows = cube['cases']
    require(len({x['id'] for x in rows}) == len(rows), 'duplicate case')
    require(not any((x.get('suspect') for x in rows)), 'control mismatch. Repeat this panel before minimizing.')
    require(rows and len({len(c['values'])for c in rows})==1,'Empty or mismatched observations')
    n=len(rows[0]['values'])
    cover = {c['id']: signs(c['values']) for c in rows}
    panel = minimum(cover, required)
    witnesses = {s: sorted((k for k in panel if s in cover[k])) for s in sorted(set().union(*cover.values()))}
    classes={}
    for i in range(n):classes.setdefault(tuple(r["values"][i]for r in rows if r["id"]in panel),[]).append(i)
    groups=[v for v in classes.values()if len(v)>1]
    pair_count=sum(len(v)*(len(v)-1)//2 for v in groups)
    indistinguishable=sorted([i,j]for v in groups for i,j in combinations(v,2))if pair_count<=100000 else None
    return dict(indistinguishable_groups=groups,ambiguous_pairs=pair_count,selected=panel, required=sorted(set(required)), before=len(rows), observed_signs=len(witnesses), witnesses=witnesses, indistinguishable=indistinguishable, warning='Fitted to observed pass/fail transitions. Run before the full suite to catch known problems cheaply. It cannot rule out new regressions.')

__all__ = ['signs', 'minimum', 'design']
