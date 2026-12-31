"""Probe a model with a question, an equivalent rewrite and a minimal change that requires a new answer."""
from __future__ import annotations
from workshop_lab.evidence.verdict import holm
from workshop_lab.evidence.verdict import require
from workshop_lab.evidence.verdict import sign
PROFILES = {'base1': ('0', '0'), 'full1': ('1', 'full'), 'base2': ('2', '0'), 'core2': ('3', '1'), 'gates2': ('3', '2'), 'full2': ('3', 'full')}
PAIRS = [('base2', 'core2'), ('base2', 'gates2'), ('base2', 'full2'), ('base1', 'base2'), ('full1', 'full2'), ('base1', 'full1'), ('base1', 'full2')]

def tag(name, order,profiles=PROFILES):
    return 'q' + str(profiles[name][0]) + 'x' + name + order

def stable(scores):
    require(len(scores) >= 2 and all((len(row) == 3 and all((type(x) in (int,bool) and x in (0, 1) for x in row)) for row in scores)), 'need two or more binary triples')
    return dict(pass_all=int(all((all(row) for row in scores))), missed_rewrite=any((a and (not b) for a, b, c in scores)), missed_change=any((a and b and (not c) for a, b, c in scores)), order_flip=any(row!=scores[0]for row in scores[1:]))

def summarize(rows,runs,*,profiles=None,orders=("a","b"),comparisons=None,interaction=None):
    """Compare user-specified model profiles, repeats and a four-way interaction when supplied."""
    from itertools import combinations
    if profiles is None:
        profiles=PROFILES
        if comparisons is None:comparisons=PAIRS
        if interaction is None:interaction=("full2","full1","base2","base1")
    if comparisons is None:comparisons=list(combinations(profiles,2))
    require(profiles and rows and len(set(orders))==len(orders)>=2,"Pick profiles, blocks and distinct passes")
    expected={c["id"]for c in rows}
    require(len(expected)==len(rows)and all(set(runs[tag(k,o,profiles)])==expected for k in profiles for o in orders),
            "Unaligned triplet outcomes")
    blocks = {}
    for c in rows:
        blocks.setdefault(c['block'], []).append(c)
    metrics = {}
    for name in profiles:
        observed = {}
        for key, items in sorted(blocks.items()):
            items = sorted(items, key=lambda c: c['id'])
            require(len(items) == 3 and items[0]['expected'] == items[1]['expected'] != items[2]['expected'], 'invalid triplet')
            answers = [[runs[tag(name,o,profiles)][c['id']] for c in items] for o in orders]
            scores = [[r['ok'] for r in trial] for trial in answers]
            observed[key] = dict(group=items[0]['group'], scores=scores, answers=[[r['answer'] for r in trial] for trial in answers], **stable(scores))
        metrics[name] = dict(items=observed, correct=[sum((sum(b['scores'][j]) for b in observed.values())) for j in range(len(orders))], **{k: sum((b[k] for b in observed.values())) for k in ['pass_all', 'missed_rewrite', 'missed_change', 'order_flip']})

    def value(name, key):
        return metrics[name]['items'][key]['pass_all']
    pairs = {}
    for a,b in comparisons:
        require(a!=b and {a,b}<=set(profiles) and a+'-'+b not in pairs,'Unknown or repeated comparison')
        diff = {k: value(b, k) - value(a, k) for k in blocks}
        groups = {}
        for k, d in diff.items():
            g = blocks[k][0]['group']
            groups[g] = groups.get(g, 0) + d
        gain = sorted((k for k, d in diff.items() if d > 0))
        loss = sorted((k for k, d in diff.items() if d < 0))
        p = sign(sum((v > 0 for v in groups.values())), sum((v < 0 for v in groups.values())))
        pairs[a + '-' + b] = dict(before=a, after=b, net=len(gain) - len(loss), gained=gain, lost=loss, groups=groups, p=p)
    for name, p in holm({k: v['p'] for k, v in pairs.items()}).items():
        pairs[name]['holm'] = p
    if interaction is not None:
        require(len(interaction)==4 and set(interaction)<=set(profiles),'Select four profiles')
        a,b,c,d=interaction
        interaction={k:value(a,k)-value(b,k)-value(c,k)+value(d,k)for k in sorted(blocks)}
    return dict(profiles=metrics, comparisons=pairs, interactions=interaction)

__all__ = ['stable', 'summarize']
