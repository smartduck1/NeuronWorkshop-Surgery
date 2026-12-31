"""Find every observed grade transition, including later reversals, across tested blend strengths."""
from __future__ import annotations
def transitions(grades):
    return [dict(lower=left, upper=right, effect='pass' if grades[right] else 'fail') for left, right in zip(sorted(grades), sorted(grades)[1:]) if grades[left] != grades[right]]

__all__ = ['transitions']
