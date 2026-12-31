"""Paired correctness and exact sign tests by source clip."""
from __future__ import annotations
import math
from collections import defaultdict

def stats(rows):
    from workshop_lab.device.impact import sign_p
    rows=list(rows)
    if not rows or len({(r[0],r[1])for r in rows})!=len(rows):raise ValueError('Use unique nonempty clip and variant pairs')
    values = {}
    for i, name in enumerate(('cautious', 'broad'), 1):
        by = defaultdict(int)
        groups = defaultdict(int)
        fixes = []
        losses = []
        flips = 0
        prior = after = 0
        for k, v, y, base, low, high in rows:
            alt = (low, high)[i - 1]
            prior += base == y
            after += alt == y
            flips += base != alt
            delta = int(alt == y) - int(base == y)
            groups[k] += delta
            by[y] += delta
            if delta:
                (fixes if delta > 0 else losses).append(k + '/' + v)
        pos = sum((v > 0 for v in groups.values()))
        neg = sum((v < 0 for v in groups.values()))
        p = sign_p(pos,neg)
        values[name] = dict(n=len(rows), before=prior, after=after, flips=flips, fixed=fixes, lost=losses, group_wins=pos, group_losses=neg, groups=len(groups), sign_p=p, by_language={k: v for k, v in by.items() if v})
    return values

__all__ = ['stats']
