"""Compare matched answers across baseline, edited and repaired checkpoints. Supply IDs and parents for branch checks."""
from __future__ import annotations
from collections import Counter

def metrics(rows, *, parents=None):
    seen=set()
    result = Counter(n=0, was=0, now=0, gained=0, lost=0, protected=0, kept=0, repaired=0)
    for r in rows:
        if parents is not None and (r.get("parents")!=parents or "id" not in r):raise ValueError("Unpaired branch witnesses")
        if "id"in r:
            if r["id"]in seen or not r["id"]:raise ValueError("Duplicate or empty case ID")
            seen.add(r["id"])
        if not all(isinstance(r[k],(tuple,list)) and r[k]for k in ("truth","original","edited","current")):
            raise ValueError("Supply paired nonempty response arrays")
        for g, a, b, c in zip(r['truth'], r['original'], r['edited'], r['current'], strict=True):
            if any(x is None for x in (g,a,b,c)):raise ValueError('Incomplete answer')
            result.update(dict(n=1, was=int(a == g), now=int(c == g), gained=int(c == g != a), lost=int(a == g != c), protected=int(b == g != a), kept=int(c == g == b != a), repaired=int(a == g == c != b)))
    if not result['n']:raise ValueError('No measurements')
    return dict(result)

__all__ = ['metrics']
