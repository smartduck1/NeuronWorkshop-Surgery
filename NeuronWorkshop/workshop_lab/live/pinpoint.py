"""Enumerate small switch sets and measure logit contributions on matched prefixes."""
from __future__ import annotations
import itertools
import math
from wsp_tools.wsp_chaintrace import need

def subsets(parts):
    need(len(set(parts))==len(parts) and 0<len(parts)<=18,"choose 1 to 18 distinct switches")
    return [tuple(g) for n in range(len(parts) + 1) for g in itertools.combinations(parts, n)]

def factors(parts, results):
    """Matched-context contributions. Refuse to attribute logits across different prefixes."""
    by = {tuple(r['parts']): r for r in results}
    need(len(results) == len(by) == 2 ** len(parts) and set(by) == set(subsets(parts)), 'missing combinations')
    flips = [g for g, v in by.items() if v['state'] == 'rival']
    minima = [list(g) for g in flips if not any((set(t) < set(g) for t in flips))]
    restores = []
    for g in by:
        for p in g:
            prev = tuple((i for i in g if i != p))
            if by[g]['state'] == 'rival' and by[prev]['state'] == 'correct':
                restores.append(dict(with_edit=list(g), removed=p))
    if any("prefix" in v for v in results):
        need(all("prefix"in v and v["prefix"]==by[()]["prefix"] for v in results),"changed comparison prefix")
    need(all(v["margin"]is None or math.isfinite(v["margin"])for v in results),"invalid margin")
    complete = all((r['margin'] is not None for r in results))
    attribution = {}
    if complete:
        n = len(parts)
        for p in parts:
            paired = []
            for g in by:
                if p in g:
                    continue
                larger = tuple((i for i in parts if i == p or i in g))
                delta = by[larger]['margin'] - by[g]['margin']
                paired.append((delta, delta / (n * math.comb(n - 1, len(g)))))
            attribution[p] = dict(mean=sum((y for _, y in paired)), smallest=min((x for x, _ in paired)), largest=max((x for x, _ in paired)))
        need(math.isclose(sum((x['mean'] for x in attribution.values())), by[tuple(parts)]['margin'] - by[()]['margin'], abs_tol=1e-06), 'contributions do not add up')
    return dict(first_rival_sets=minima, single_omissions=restores, attribution=attribution, complete=complete)

__all__ = ['subsets', 'factors']
