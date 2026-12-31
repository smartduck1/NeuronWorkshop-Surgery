"""Find minimal rollbacks and shortest guard-preserving paths inside a measured checkpoint cube."""
from __future__ import annotations
import itertools
from collections import deque
from workshop_lab.evidence.cube import label,names_for
from workshop_core.common import require,as_int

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
    n=len(names_for(len(sets)))
    as_int(start,"start",0,len(sets)-1)
    as_int(target,"target",0,len(sets)-1)
    if not guards<=sets[start]or not guards<=sets[target]:return None
    q = deque([[start]])
    seen = {start}
    while q:
        route = q.popleft()
        n = route[-1]
        if n == target:
            return route
        for b in (1<<i for i in range(len(sets).bit_length()-1)):
            k = n ^ b
            if k not in seen and guards <= sets[k]:
                q.append(route + [k])
                seen.add(k)
    return None

def edges(sets, route,*,names=None):
    names=names_for(len(sets),names)
    require(all(type(k)is int and 0<=k<len(sets)for k in route)and all((i^j).bit_count()==1 for i,j in zip(route,route[1:])), 'Supply adjacent valid masks')
    return [dict(before=i, after=j, component=label(i ^ j,names), action='add' if j > i else 'undo', fixed=sorted(sets[j] - sets[i]), lost=sorted(sets[i] - sets[j])) for i, j in zip(route, route[1:])]

def trace(sets, key,*,names=None,limit=None):
    names=names_for(len(sets),names)
    require(limit is not None or len(names)<=7,'Supply an explicit path limit above seven switches')
    orders=itertools.permutations(1<<i for i in range(len(names)))
    if limit is not None:orders=itertools.islice(orders,as_int(limit,'path limit',1,50000))
    histories = []
    for steps in orders:
        route = [0]
        for b in steps:
            route.append(route[-1] | b)
        state = [int(key in sets[n]) for n in route]
        changes = [dict(step=idx + 1, component=label(b,names), before=route[idx], after=route[idx + 1], kind='fixed' if state[idx + 1] else 'lost') for idx, b in enumerate(steps) if state[idx + 1] != state[idx]]
        histories.append(dict(route=route, correct=state, changes=changes))
    return histories

__all__ = ['fit', 'conflict', 'path', 'edges', 'trace']
