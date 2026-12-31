"""Replay order-locked native trials. Separate exact correctness, rewrites, drift and regression."""
from __future__ import annotations
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from collections import defaultdict
from decimal import Decimal

def read(path):
    return json.loads(path.read_bytes())

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def unwrap(raw):
    s = unicodedata.normalize('NFC', raw).strip().replace('−', '-')
    for pat in ['\\x60{3}(?:json|text|python)?\\s*([\\s\\S]*?)\\s*\\x60{3}', '\\*\\*([^*]+)\\*\\*', '\\x60([^\\x60]+)\\x60', '\\$([^$]+)\\$', '\\\\\\[\\s*([\\s\\S]+?)\\s*\\\\\\]', '\\\\\\(\\s*([\\s\\S]+?)\\s*\\\\\\)', '\\\\boxed\\{([^{}]+)\\}']:
        m = re.fullmatch(pat, s, flags=re.I)
        if m:
            s = m[1].strip()
    return s

def grade(case, answer, stop='stop'):
    """Never execute a prediction. Accept whole values only, never substrings or unfinished answers."""
    if stop != 'stop':
        return (False, 'incomplete')
    s = unwrap(answer)
    target = case['expected']
    kind = case['kind']
    if kind == 'array':
        try:
            seq = json.loads(s)
        except (ValueError, RecursionError):
            return (False, 'format')
        if type(seq) is not list or not all((type(x) is int for x in seq)):
            return (False, 'format')
        ok = seq == target
    elif kind in ['int', 'decimal']:
        field = re.fullmatch('\\{\\s*"(?:answer|content|result)"\\s*:\\s*("[+-]?[0-9.]+"|[+-]?[0-9.]+)\\s*\\}', s)
        if field:
            s = field[1].strip('"')
        if not re.fullmatch('[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)', s):
            return (False, 'format')
        ok = Decimal(s) == Decimal(str(target))
    elif kind == 'word':
        s = s.removesuffix('.').strip()
        if len(s) > 1 and s[0] in '"\'' and (s[-1] == s[0]):
            s = s[1:-1]
        if not s.isalpha():
            return (False, 'format')
        ok = s.casefold() == target.casefold()
    else:
        raise ValueError(kind)
    return (ok, 'correct' if ok else 'wrong')

def deck_data(deck):
    """Accept an explicit plan with a row list. No machine-specific file names."""
    plan,rows=deck['plan'],deck['rows']
    if 'id'in deck:
        from workshop_core.common import digest
        require(digest([plan,rows])==deck['id'],'Registered panel changed')
    require(len(set(c['id']for c in rows))==len(rows)>0,"Duplicate or empty suite")
    return plan,{},rows

def load_family(family,trials,deck):
    rows=deck[2]
    runs=trials[family]
    require(set(runs)=={a+b for a in "03"for b in "abc"},"Expected three repeats per arm")
    cases={r['id']for r in rows}
    require(all(set(v)==cases for v in runs.values()),"Mismatched cases")
    return runs

def sign(pos, neg):
    n = pos + neg
    return min(1, 2 * sum((math.comb(n, i) for i in range(min(pos, neg) + 1))) / 2 ** n)

def holm(p):
    result = {}
    prev = 0.0
    for i, key in enumerate(sorted(p, key=p.get)):
        result[key] = prev = max(prev, min(1.0, (len(p) - i) * p[key]))
    return result

def classify(x, y):
    if min(x) != max(x) or min(y) != max(y):
        return 'unstable'
    return {(0, 1): 'fixed', (1, 0): 'lost', (1, 1): 'both correct', (0, 0): 'both wrong'}[x[0], y[0]]

def paired(a, b):
    return dict(fixes=sum((x == 0 and y == 1 for x, y in zip(a, b, strict=True))), losses=sum((x == 1 and y == 0 for x, y in zip(a, b, strict=True))))

def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    diffs = {k: statistics.mean((r['lower'] for r in v)) for k, v in groups.items()}
    upper = statistics.mean((statistics.mean((r['upper'] for r in v)) for v in groups.values()))
    pos = sum((x > 0 for x in diffs.values()))
    neg = sum((x < 0 for x in diffs.values()))
    byarm = [[r[arm] for r in rows] for arm in ('before', 'after')]
    return dict(n=len(rows), groups=len(groups), status=dict(Counter((r['change'] for r in rows))), before=list(map(sum, zip(*byarm[0]))), after=list(map(sum, zip(*byarm[1]))), wins=pos, losses=neg, p=sign(pos, neg), lower=statistics.mean(diffs.values()), upper=upper, diffs=diffs, raw_rewrites_kept=sum((r['rewrite'] for r in rows)), paired=[paired([z[j] for z in byarm[0]], [z[j] for z in byarm[1]]) for j in range(len(byarm[0][0]))])

def analyse(rows, runs):
    core = [c for c in rows if c['split'] != 'echo']
    echoes = [c for c in rows if c['split'] == 'echo']
    results = []
    for c in core:
        r = {t: v[c['id']] for t, v in runs.items()}
        a, b = [[r[k + s]['ok'] for s in 'abc'] for k in '03']
        change = classify(a, b)
        rewrite = change == 'both correct' and any((r['0' + s]['answer'] != r['3' + s]['answer'] for s in 'abc'))
        results.append(dict(c, before=a, after=b, change=change, lower=min(b) - max(a), upper=max(b) - min(a), rewrite=rewrite, observations=r, matched_loss=any((i > j for i, j in zip(a, b)))))
    keys = [c['id'] for c in core]

    def noise(pairs):
        pairs=list(pairs)
        if not pairs:return dict(n=0,fixes=0,losses=0,flips=0,answer_changes=0)
        x, y = zip(*pairs)
        u = [v['ok'] for v in x]
        v = [w['ok'] for w in y]
        d = paired(u, v)
        return dict(n=len(x), **d, flips=d['fixes'] + d['losses'], answer_changes=sum((a['answer'] != b['answer'] for a, b in zip(x, y))))
    drift = {}
    for k in '03':
        drift[k] = dict(same_order=noise(((runs[k + 'a'][key], runs[k + 'c'][key]) for key in keys)), reverse=noise(((runs[k + 'a'][key], runs[k + 'b'][key]) for key in keys)), echoes=noise(((runs[k + s][c['copy_of']], runs[k + s][c['id']]) for s in 'abc' for c in echoes)), reversed_only=[key for key in keys if runs[k + 'a'][key]['ok'] == runs[k + 'c'][key]['ok'] != runs[k + 'b'][key]['ok']])

    def by(key, within):
        return {s: summarize([r for r in within if r[key] == s]) for s in sorted(set((r[key] for r in within)))}
    return dict(cases=results, by_split=by('split', results), by_domain=by('domain', [r for r in results if r['split'] == 'fresh']), drift=drift, repeatable_losses=[r['id'] for r in results if r['change'] == 'lost'], anchor_risk=[r['id'] for r in results if r['split'] == 'anchor' and r['matched_loss']], grades={t: dict(Counter((w['status'] for w in rec.values()))) for t, rec in runs.items()})

def gate(summary, plan):
    require(set(summary) == set(plan['families']), 'all registered comparisons required')
    adj = holm({key: v['by_split']['fresh']['p'] for key, v in summary.items()})
    for k, v in summary.items():
        s = v['by_split']['fresh']
        reasons = []
        if s['groups'] < plan['min_groups']:
            reasons.append('too few template groups')
        if s['lower'] < plan['min_gain']:
            reasons.append('gain below the required floor')
        if adj[k] > plan['alpha'] or s['wins'] <= s['losses']:
            reasons.append('insufficient evidence across templates')
        if plan['block_stable_losses'] and v['repeatable_losses']:
            reasons.append('repeatable regression')
        if plan['block_anchor_losses'] and v['anchor_risk']:
            reasons.append('prior guard lost on a paired run')
        v.update(holm=adj[k], blockers=reasons, decision='hold' if reasons else 'eligible on this test only')
    return summary

__all__ = ['unwrap', 'grade', 'sign', 'holm', 'classify', 'paired', 'summarize', 'analyse', 'gate']
