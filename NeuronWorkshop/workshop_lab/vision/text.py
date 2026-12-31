"""Build a byte-weighted, sparse multilingual page classifier. Do not use OCR evaluation pages for fitting."""
from __future__ import annotations
import struct
import unicodedata
import numpy as np
from workshop_lab.vision.vision_inputs import check

def words(text):
    s = unicodedata.normalize('NFC', text.lower())
    return ''.join((c if c.isalpha() else ' ' for c in s)).split()

def grams(text):
    found = set()
    for word in words(text):
        symbols = [95] + list(map(ord, word)) + [95]
        for j in range(len(symbols) - 1):
            h = 2166136261
            for u, x in enumerate(symbols[j:j + 4]):
                h = (h ^ x) * 16777619 & 4294967295
                if u >= 1:
                    found.add(h - (4294967296 if h >= 2147483648 else 0))
    return sorted(found)

def fold(s):
    return ''.join((c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c)))

def encode(vec, records):
    x = vec.transform([t for _, t, _ in records]).astype('f')
    y = np.array([i for i, _, _ in records])
    task = np.array([s for _, _, s in records])
    return (x, y, task)

def tobytes(keys, langs, w):
    keys=np.asarray(keys)
    check(keys.ndim==1 and keys.dtype.kind in 'iu' and len(set(keys))==len(keys) and all(-2**31<=int(k)<2**31 for k in keys),'Invalid features')
    check(len(set(langs))==len(langs)>=2 and all(len(k)==2 and k.isascii()and k.isalpha()for k in langs),'Use distinct two-letter codes')
    check(w.ndim==2 and len(w) == len(keys) and w.shape[1] == len(langs) < 128 and (w.dtype == np.int8), 'bad matrix')
    nz = np.where(np.any(w, axis=1))[0]
    order = nz[np.argsort(keys[nz])]
    out = bytearray(b'PTX1')
    out.extend(struct.pack('<ii', len(langs), len(order)))
    out.extend(''.join(langs).encode('ascii'))
    for i in order:
        active = np.flatnonzero(w[i])
        out.extend(struct.pack('<iB', int(keys[i]), len(active)))
        pairs = np.stack([active, w[i, active]], axis=1).astype('i1')
        out.extend(pairs.tobytes())
    return bytes(out)

def unpack(b):
    check(len(b)>=12 and b[:4] == b'PTX1', 'magic')
    c, n = struct.unpack_from('<ii', b, 4)
    check(2<=c<128 and 0<=n<=(len(b)-12-2*c)//7,"Invalid table sizes")
    langs = [b[i:i + 2].decode('ascii') for i in range(12, 12 + c * 2, 2)]
    check(len(set(langs))==c and all(k.isalpha()for k in langs),'Invalid language codes')
    off = 12 + c * 2
    postings = {}
    for _ in range(n):
        check(off+5<=len(b),'Truncated entry')
        k, m = struct.unpack_from('<iB', b, off)
        off += 5
        check(0 < m <= c and k not in postings and off+2*m<=len(b), 'corrupt')
        v = np.frombuffer(b, dtype='i1', count=2 * m, offset=off).reshape(-1, 2)
        check((v[:, 0] >= 0).all() and (v[:, 0] < c).all() and (np.diff(v[:, 0]) > 0).all(), 'classes')
        postings[k] = v
        off += m * 2
    check(off == len(b), 'trailing')
    return (langs, postings)

def score(text, pair):
    langs, t = pair
    a = np.zeros(len(langs), dtype=np.int32)
    n = 0
    for h in grams(text):
        v = t.get(h)
        if v is None:
            continue
        n += 1
        a[v[:, 0]] += v[:, 1]
    r = (-a).argsort(kind='stable')
    return dict(top=langs[r[0]] if n and a[r[0]]>a[r[1]]else None, raw=int(a[r[0]]), gap=int(a[r[0]] - a[r[1]]), matched=n)

__all__ = ['words', 'grams', 'fold', 'encode', 'tobytes', 'unpack', 'score']
