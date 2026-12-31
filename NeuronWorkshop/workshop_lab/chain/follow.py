"""When a reserve exposes a loss, open a new branch. Keep the original result and test the entire subset lattice."""
from __future__ import annotations
import itertools

from workshop_lab.chain.q4_trace import check

def lattice(mask):
    check(not set(mask)-set('01'),'Expected a binary mask')
    ids = [j for j, v in enumerate(mask) if v == '1']
    check(1 <= len(ids) <= 8, 'require one to eight toggles')
    return [''.join(('1' if j in grp else '0' for j in range(len(mask)))) for k in range(len(ids) + 1) for grp in itertools.combinations(ids, k)]

def minimal_sets(bank,labels=None):
    bank=list(bank)
    if not bank:return []
    if len(set(bank))!=len(bank):raise ValueError('Repeated mask')
    labels=list(range(len(bank[0]))) if labels is None else labels
    check(all(len(m)==len(labels) and not (set(m)-set("01")) for m in bank),"Invalid masks")
    found = []
    for m in sorted(bank, key=lambda x: x.count('1')):
        on = {j for j, t in enumerate(m) if t == '1'}
        if not any((prev <= on for prev in found)):
            found.append(on)
    return [[labels[j] for j in sorted(q)] for q in found]

__all__ = ['lattice', 'minimal_sets']
