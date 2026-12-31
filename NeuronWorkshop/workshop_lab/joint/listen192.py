"""Score a caller-supplied transcript against an independently captured readback in Unicode."""
from __future__ import annotations
import re

def words(s):
    import unicodedata
    norm=unicodedata.normalize("NFC",s.casefold()).replace("'","").replace("’","")
    return "".join(c if c.isalnum()or unicodedata.category(c).startswith("M")else " " for c in norm).split()

def edits(x, y):
    a = list(range(len(y) + 1))
    for i, w in enumerate(x):
        b = [i + 1]
        for j, v in enumerate(y):
            b.append(min(a[j + 1] + 1, b[-1] + 1, a[j] + (v != w)))
        a = b
    return a[-1]

def grade(row, got):
    x = words(row['text'])
    if not x:raise ValueError('Empty reference transcript')
    y = words(got)
    return dict(**row, heard=got, n=len(x), errors=edits(x, y), exact=x == y, character_errors=edits(''.join(x), ''.join(y)))

__all__ = ['words', 'edits', 'grade']
