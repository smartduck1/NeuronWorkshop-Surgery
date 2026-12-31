"""Measure app routing consequences on frozen script predictions, including abstentions."""
from __future__ import annotations
import numpy as np
from workshop_lab.vision.vision_inputs import check
NAMES=("latin","cyrillic","korean","greek","ethiopic")
TARGET = np.array([0, 1, 2, 3, 0, -2, 4])

def grade(y,a,b,*,targets=TARGET):
    targets=np.asarray(targets)
    check(targets.ndim==1 and targets.size and targets.dtype.kind in 'iu',"Invalid class map")
    n=targets.max()
    check(a.shape == b.shape == y.shape and a.ndim == 1 and (y.dtype.kind in 'iu') and np.all((y >= 0) & (y < len(targets))) and np.all((a >= -1) & (a <= n)) and np.all((b >= -1) & (b <= n)), 'bad choices')
    target = targets[y]
    valid = target != -2
    paired = valid & (a >= 0) & (b >= 0)
    ok = target == a
    after = target == b
    return dict(n=len(y), classified=int(valid.sum()), paired=int(paired.sum()), neutral_unscored=int((~valid).sum()), changed=int((a != b).sum()), correct_before=int(ok.sum()), correct_after=int(after.sum()), both_chose_fixed=int(np.sum(paired & ~ok & after)), both_chose_lost=int(np.sum(paired & ok & ~after)), fallback_to_correct=int(np.sum((a == -1) & after)), correct_to_fallback=int(np.sum(ok & (b == -1))), fallback_to_wrong=int(np.sum((a == -1) & valid & (b >= 0) & ~after)), wrong_to_fallback=int(np.sum((b == -1) & valid & (a >= 0) & ~ok)), numeric_changed=int(np.sum(~valid & (a != b))), unknown_before=int((a < 0).sum()), unknown_after=int((b < 0).sum()))

def verdict(results):
    """Abstain when fallback or unscored numeric rows changed."""
    check(bool(results), 'no scores')
    flags = []
    if any((r['both_chose_lost'] for r in results.values())):
        flags.append('incorrect_reader')
    if any((sum((r[k] for k in ('fallback_to_correct', 'fallback_to_wrong', 'correct_to_fallback', 'wrong_to_fallback'))) for r in results.values())):
        flags.append('fallback_needs_ocr_review')
    if any((r['numeric_changed'] for r in results.values())):
        flags.append('numeric_needs_ocr_review')
    if not any((r['both_chose_fixed'] for r in results.values())):
        flags.append('no_reader_gain')
    return dict(clear_to_test_ocr=not flags, reasons=flags)

__all__ = ['grade', 'verdict']
