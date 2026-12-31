"""Compare complete responses, accepted alternatives and task-specific response codes."""
from __future__ import annotations
import re
import unicodedata
from workshop_lab.frontier.route_demo import CODES

def norm_text(s):
    return re.sub('\\s+', ' ', unicodedata.normalize('NFKC', s).casefold()).strip(' "\'').rstrip(' .!?,"\'')

def accepted(answer, spec):
    return bool(norm_text(answer)) and norm_text(answer) in {norm_text(x) for x in spec.split('|')}

def classify_transition(before, after, spec):
    a, b = (accepted(before, spec), accepted(after, spec))
    if a and b:
        return 'same_correct' if before == after else 'different_correct'
    if a:
        return 'regression'
    if b:
        return 'improvement'
    return 'both_wrong'

def score(outputs, baseline, examples):
    rows = []
    for (prompt, expected), before, after in zip(examples, baseline, outputs, strict=True):
        rows.append(dict(prompt=prompt, expected=expected, before=before, after=after, status=classify_transition(before, after, expected)))
    return dict(total=len(rows), baseline=sum((accepted(r['before'], r['expected']) for r in rows)), correct=sum((accepted(r['after'], r['expected']) for r in rows)), changed=sum((r['before'] != r['after'] for r in rows)), regressions=sum((r['status'] == 'regression' for r in rows)), improvements=sum((r['status'] == 'improvement' for r in rows)), equivalent_changes=sum((r['status'] == 'different_correct' for r in rows)), cases=rows)

def routed(triples, prefixes, *, codes=None):
    """Build a labelled panel from aligned prompt groups and any explicit class codes."""
    classes=list(CODES if codes is None else codes)
    rows=list(triples)
    if not classes or len(set(classes))!=len(classes) or any(len(t)!=len(classes)for t in rows):
        raise ValueError("Provide a distinct code for every class in each row")
    return [(prefix+t,classes[i]) for prefix in prefixes for triple in rows for i,t in enumerate(triple)]

def brief(stats):
    return {k: v for k, v in stats.items() if k != 'cases'}

__all__ = ['norm_text', 'accepted', 'classify_transition', 'score', 'brief','routed']
