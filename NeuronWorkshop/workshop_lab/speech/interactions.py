"""Separate merge gains from losses, using both parent replays on the same answers."""
from __future__ import annotations
from workshop_lab.speech.history import grade

def interaction(history, suite, root, left, right, merged):
    """Classify each case by root, left, right and merge correctness, in that order.

    rescued_by_merge includes only cases broken by both parents. A repair
    needed by one parent alone is reported separately under recovered_parent_loss.
    """
    if set(history.node(merged)['parents']) != {left, right} or left == right:
        raise ValueError('Expected the two direct parents')
    if not all((root in history.ancestors(n) for n in [left, right])):
        raise ValueError('Need a shared baseline')
    spec = history.cases(suite)
    predictions = [history.answers(suite, n) for n in [root, left, right, merged]]
    patterns = {format(i, '04b'): [] for i in range(16)}
    for k, row in spec.items():
        bits = ''.join((str(int(grade(row, p[k]))) for p in predictions))
        patterns[bits].append(k)
    return dict(order=[root, left, right, merged], suite=suite, patterns=patterns, counts={k: len(v) for k, v in patterns.items()}, only_merge_fixes=patterns['0001'], only_merge_breaks=patterns['1110'], rescued_by_merge=patterns['1001'], both_parent_gains_lost=patterns['0110'], recovered_parent_loss=sorted(patterns['1011']+patterns['1101']), lost_parent_gain=sorted(patterns['0010']+patterns['0100']+patterns['0110']))

__all__ = ['interaction']
