"""Paired answer scoring for a local JSONL evaluation, with no model judge."""
from __future__ import annotations
import math
from collections import Counter
from collections import defaultdict
from workshop_lab.frontier.behavior import accepted

def grade(answer, record):
    if not isinstance(answer, str):
        raise ValueError('Answers must be strings')
    if ('accept' in record) == ('number' in record):
        raise ValueError('Use exactly one of accept or number')
    if 'number' in record:
        from workshop_lab.vision.history import grade as checked
        return checked(record,answer)
    aliases = record['accept']
    if not isinstance(aliases, list) or not aliases or (not all((isinstance(a, str) and a.strip() for a in aliases))):
        raise ValueError('accept must be a nonempty list of strings')
    if record.get('exact', False):
        return answer in aliases
    if any(('|' in a for a in aliases)):
        raise ValueError('Use exact mode for literal | characters')
    return accepted(answer, '|'.join(aliases))

def paired(records):
    counts = defaultdict(Counter)
    seen = set()
    details = []
    for r in records:
        key = r['id']
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f'Duplicate or invalid id {key!r}')
        seen.add(key)
        a, b = (grade(r[k], r) for k in ('before', 'after'))
        changed = r['before'] != r['after']
        group = r.get('group', 'general')
        if not isinstance(group, str) or group == 'all':
            raise ValueError('Use a string group name other than all')
        for name in ('all', group):
            counts[name].update(dict(n=1, correct_before=int(a), correct_after=int(b), improvements=int(b and (not a)), regressions=int(a and (not b)), changed_correct=int(a and b and changed), both_wrong=int(not a and (not b))))
        details.append(dict(id=key, before_ok=a, after_ok=b, changed=changed))
    if not seen:
        raise ValueError('No examples')
    for c in counts.values():
        n = c['improvements'] + c['regressions']
        k = min(c['improvements'], c['regressions'])
        from workshop_lab.device.impact import sign_p
        c['exact_p']=sign_p(c['improvements'],c['regressions'])
        c['delta_points'] = 100 * (c['correct_after'] - c['correct_before']) / c['n']
    return dict(groups=dict(counts), examples=details)

__all__ = ['grade', 'paired']
