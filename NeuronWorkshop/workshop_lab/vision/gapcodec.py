"""A Korean gap tagger's complete vocabulary. No word or phrase table."""
from __future__ import annotations
import re
import numpy as np
from workshop_lab.vision.vision_inputs import digest
from workshop_lab.vision.vision_inputs import read
from workshop_lab.vision.vision_inputs import check
L = 128
BASE = 16
LAST = BASE + 11172

def code(c):
    v = ord(c) - 44032
    if 0 <= v < 11172:
        return BASE + v
    if c.isdecimal():
        return 1
    if 'a' <= c <= 'z' or 'A' <= c <= 'Z':
        return 2
    if c in '.!?。！？':
        return 3
    if c in ',;:，':
        return 4
    if c in '()[]{}「」':
        return 5
    if c in '\'“”"‘’':
        return 6
    if c.isalpha():
        return 7
    return 8

def vector(s):
    compact = []
    gap = []
    space = False
    for c in s:
        if c.isspace():
            space = True
            continue
        k = code(c)
        gap.append(int(space) if k >= BASE and compact and (compact[-1] >= BASE) else -1)
        compact.append(k)
        space = False
    return (compact, gap)

def readset(path, part):
    from workshop_core.common import inside
    p=inside(path,part+'.npy')
    s=read(inside(path,"plan.json"))
    check(digest(p) == s['groups'][part]['sha256'] and s['codec'] == digest(__file__), 'changed input')
    d = np.load(p, allow_pickle=False)
    check(d.ndim==3 and d.dtype.kind in 'if'and np.isfinite(d).all() and np.all(d==np.trunc(d))and d.size and np.isin(d[:,1],[-1,0,1]).all() and d.shape == (len(d), 2, L) and d[:, 0].min() >= 0 and (d[:, 0].max() < LAST), 'corrupt input')
    return (d[:, 0].astype('i8'), d[:, 1].astype('f'))
RUN = re.compile('[가-힣]+')

def apply(text, score, minimum=7, threshold=0.0):
    score=np.asarray(score)
    check(score.ndim==1 and np.isfinite(score).all()and np.isfinite(threshold)and type(minimum)is int and minimum>=1
          and score.size>=sum(not c.isspace()for c in text),"Invalid spacing scores")
    pieces = []
    idx = -1
    end = 0
    for block in RUN.finditer(text):
        if block.end() - block.start() < minimum:
            continue
        pieces.append(text[end:block.start()])
        idx += sum((not c.isspace() for c in text[end:block.start()]))
        for j, c in enumerate(block.group()):
            idx += 1
            if j > 0 and score[idx] > threshold:
                pieces.append(' ')
            pieces.append(c)
        end = block.end()
    pieces.append(text[end:])
    result = ''.join(pieces)
    check(text.replace(' ', '') == result.replace(' ', ''), 'spacing edit altered text')
    return result

__all__ = ['code', 'vector', 'apply', 'readset']
