"""Diagnose known checkpoint behavior from graded answers using a minimum-depth decision tree."""
from __future__ import annotations
import itertools
from functools import lru_cache
from workshop_lab.evidence.equivalence import equivalent
from workshop_lab.evidence.verdict import require
from workshop_lab.evidence.portability import stop_reason

def optimum(keys, signatures):
    """Exact minimax depth over observed, noiseless signatures. Ties minimize total path length."""
    names = tuple(sorted(signatures))
    require(len(keys) == len(set(keys)) and 0 < len(keys) <= 22 and (0 < len(names) <= 18), 'bad fingerprint dimensions')
    require(all((len(row) == len(keys) and all((type(v) is int and v in (0, 1) for v in row)) for row in signatures.values())), 'binary grades required')

    @lru_cache(None)
    def solve(ids):
        best = None
        for j, key in enumerate(keys):
            miss = tuple((i for i in ids if not signatures[i][j]))
            hit = tuple((i for i in ids if signatures[i][j]))
            if not miss or not hit:
                continue
            a, b = (solve(miss), solve(hit))
            rank = (1 + max(a['depth'], b['depth']), len(ids) + a['total'] + b['total'], key)
            if best is None or rank < best[0]:
                best = (rank, dict(depth=rank[0], total=rank[1], ask=key, correct=b, incorrect=a))
        if best is None:
            return dict(depth=0, total=0, matches=list(ids))
        return best[1]
    answer = solve(names)
    return answer

def locate(keys, signatures, observed, errors=0):
    require(type(errors) is int and 0 <= errors <= len(keys), 'invalid error allowance')
    require(set(observed) <= set(keys) and all((type(v) is int and v in (0, 1) for v in observed.values())), 'invalid observation')
    distances = {k: [q for q, v in zip(keys, row, strict=True) if q in observed and observed[q] != v] for k, row in signatures.items()}
    active = sorted((k for k, v in distances.items() if len(v) <= errors))
    splits = []
    for j, q in enumerate(keys):
        if q in observed:
            continue
        sizes = [sum((len(distances[k]) + (signatures[k][j] != y) <= errors for k in active)) for y in (0, 1)]
        if active and len({signatures[k][j] for k in active}) > 1:
            counts = [sum((signatures[k][j] == y for k in active)) for y in (0, 1)]
            splits.append((max(sizes), max(counts), q))
    next_q = None
    if len(active) > 1 and splits:
        if errors:
            next_q = min(splits)[-1]
        else:
            next_q = optimum(keys, {k: signatures[k] for k in active}).get('ask')
    return dict(status='unknown' if not active else 'ambiguous' if len(active) > 1 else 'compatible', compatible=active, next=next_q, mismatches=distances, observed=observed, error_budget=errors)

def design(cube,win,*,platforms=("left","right")):
    require(len(platforms)==len(set(platforms))==2 and all(z.get("control_clean",z.get("controls_ok"))for z in (cube,win)),"control mismatch")
    keys = [c['id'] for c in cube['cases']]
    require(keys == [c['id'] for c in win['cases']], 'unmatched panel order')
    signatures={platform+"-"+str(n):[r["values"][n]for r in data["cases"]]
        for platform,data in zip(platforms,(cube,win))
        for n in data.get("present",range(len(data["cases"][0]["values"])))}
    require(len(signatures)>1,"Compare at least two observed configurations")
    tree = optimum(keys, signatures)
    tests = []
    for name, vals in signatures.items():
        answers = dict(zip(keys, vals, strict=True))
        node = tree
        route = []
        while 'ask' in node:
            key = node['ask']
            route.append(key)
            node = node['correct' if answers[key] else 'incorrect']
        require(name in node['matches'], 'unreachable signature')
        tests.append(dict(profile=name, questions=route, matches=node['matches']))
    dist = [(sum((i != j for i, j in zip(signatures[a], signatures[b]))), a, b) for a, b in itertools.combinations(signatures, 2)]
    min_d = min((t[0] for t in dist))
    return dict(keys=keys, signatures=signatures, tree=tree, paths=tests, min_distance=min_d, closest=[[a, b] for d, a, b in dist if d == min_d], note='A new checkpoint can reproduce old answers. Check file digests separately.')

def grades(panel, rows):
    byid = {c['id']: c for c in panel}
    out = {}
    for r in rows:
        key = r['id']
        require(key in byid and key not in out and (type(r['answer']) is str), 'unknown or duplicate diagnostic')
        out[key]=int(equivalent(byid[key],r['answer'],stop_reason(r))[0])
    return out

__all__ = ['optimum', 'locate', 'design', 'grades']
