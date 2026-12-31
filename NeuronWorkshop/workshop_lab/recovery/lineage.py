"""Track failures across separate branches of a checkpoint tree without claiming causality."""
from __future__ import annotations
from workshop_lab.recovery.eval import require

def classify(votes):
    require(votes and all((type(v) is int and v in (0, 1) for v in votes)), 'bad votes')
    return 'pass' if all(votes) else 'fail' if not any(votes) else 'mixed'

def transition(a, b):
    if a == 'mixed' or b == 'mixed':
        return 'unsettled'
    return {('pass', 'fail'): 'loss', ('fail', 'pass'): 'recovery', ('pass', 'pass'): 'kept', ('fail', 'fail'): 'open'}[a, b]

__all__ = ['classify', 'transition']
