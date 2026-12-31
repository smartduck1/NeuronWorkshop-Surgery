"""Read-only, CPU-only paired replay. Each result must belong to its planned profile and suite."""
from __future__ import annotations
from workshop_lab.evidence.verdict import require,sign

def contrast(a, b):
    require(set(a) == set(b) and all(((a[k]['prompt'], a[k]['expected']) == (b[k]['prompt'], b[k]['expected']) for k in a)), 'unpaired')
    return dict(n=len(a), before=sum((v['ok'] for v in a.values())), after=sum((v['ok'] for v in b.values())), token_diff=[k for k in a if a[k]['tokens'] != b[k]['tokens']], fixes=[k for k in a if a[k]['ok'] < b[k]['ok']], losses=[k for k in a if a[k]['ok'] > b[k]['ok']], correct_rewrites=[k for k in a if a[k]['ok'] == b[k]['ok'] == 1 and a[k]['answer'] != b[k]['answer']])

def clock_summary(conditions,*,baseline):
    """Compare all observed clock conditions against a caller-selected control."""
    require(baseline in conditions,"Unknown baseline")
    return {name:contrast(conditions[baseline],v) for name,v in conditions.items() if name!=baseline}

def matched(orders, src, dst):
    require(len(orders)>=2 and all((src in o and dst in o for o in orders)), 'missing profiles')
    runs = [(o[src], o[dst]) for o in orders]
    for a, b in runs:
        contrast(a, b)
    for a, b in runs[1:]:
        contrast(runs[0][0], a)
    keys = [k for k, c in runs[0][0].items() if c['split'] != 'echo']
    stats = {}
    items = []
    for k in keys:
        c = runs[0][0][k]
        vals = [[x[j][k] for x in runs] for j in (0, 1)]
        x, y = [[v['ok'] for v in t] for t in vals]
        change = 'fixed' if not any(x) and all(y) else 'lost' if all(x) and (not any(y)) else 'unstable' if min(x) != max(x) or min(y) != max(y) else 'retained' if all(x) else 'wrong'
        items.append(dict(id=k, split=c['split'], group=c['group'], prompt=c['prompt'], expected=c['expected'], before=[v['answer'] for v in vals[0]], after=[v['answer'] for v in vals[1]], x=x, y=y, change=change, risk=bool(all(x) and (not all(y))), rewrite=bool(all(x + y) and any((a['answer'] != b['answer'] for a, b in zip(*vals))))))
    for split in sorted(set((x['split'] for x in items)) | {'all'}):
        records = [x for x in items if split == 'all' or x['split'] == split]
        totals = {g: sum((sum(x['y']) - sum(x['x']) for x in records if x['group'] == g)) for g in {r['group'] for r in records}}
        pos = sum((x > 0 for x in totals.values()))
        neg = sum((x < 0 for x in totals.values()))
        stats[split] = dict(n=len(records), before=[sum((x['x'][i] for x in records)) for i in range(len(orders))], after=[sum((x['y'][i] for x in records)) for i in range(len(orders))], fixed=[r['id'] for r in records if r['change'] == 'fixed'], lost=[r['id'] for r in records if r['change'] == 'lost'], at_risk=[r['id'] for r in records if r['risk']], unstable=sum((r['change'] == 'unstable' for r in records)), rewrites=sum((r['rewrite'] for r in records)), wins=pos, losses=neg, p=sign(pos, neg))
    return dict(stats=stats, items=items)

__all__ = ['contrast', 'clock_summary', 'matched']
