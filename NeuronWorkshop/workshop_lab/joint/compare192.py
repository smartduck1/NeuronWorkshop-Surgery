"""Pair reference and second-listener transcripts. Normalize simple English integer spelling while preserving raw scores."""
from __future__ import annotations
import re
SMALL = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()

def normalize(s):
    from .listen192 import words
    tape=words(s)
    tokens = []
    for x in tape:
        if re.fullmatch('[1-9][0-9]?|0', x):
            n = int(x)
            if n < 20:
                tokens.append(SMALL[n])
            else:
                tokens.append(TENS[n // 10])
                if n % 10:
                    tokens.append(SMALL[n % 10])
        else:
            tokens.append(x)
    return tokens

def score(x, y):
    a = list(range(len(y) + 1))
    for i, c in enumerate(x):
        b = [i + 1]
        for j, d in enumerate(y):
            b.append(min(a[j + 1] + 1, b[-1] + 1, a[j] + (c != d)))
        a = b
    return a[-1]

__all__ = ['normalize', 'score']
