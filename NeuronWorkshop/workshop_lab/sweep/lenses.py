"""Learn complementary acoustic classifiers from fit-only statistics. Freeze two candidates using screening data only."""
from __future__ import annotations
import itertools
import numpy as np
from scipy.linalg import solve

def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-06)

def expert(x, y, lam):
    if x.ndim!=2 or y.shape!=(len(x),) or not len(x) or y.dtype.kind not in "iu" or not np.isfinite(x).all():
        raise ValueError("Invalid data")
    n=len(np.unique(y))
    if n<2 or y.min()!=0 or y.max()!=n-1 or lam<=0:raise ValueError("Use consecutive class IDs and positive ridge")
    means = np.stack([x[y == j].mean(0, dtype=np.float64) for j in range(n)])
    gram = np.zeros((x.shape[1], x.shape[1]), np.float64)
    for j in range(n):
        r = x[y == j] - means[j]
        gram += r.T @ r / (len(r) * n)
    gram.flat[::len(gram) + 1] += lam * max(1e-12,np.trace(gram) / len(gram))
    w = solve(gram, means.T, assume_a='pos').T
    b = -0.5 * np.sum(w * means, axis=1)
    return (w.astype('f'), b.astype('f'))

def fit(x, y,*,split=None):
    split=split if split is not None else x.shape[1]//2
    if not 0<split<x.shape[1]:raise ValueError('Invalid feature split')
    data = {}
    for j, z in enumerate((x[:, :split], x[:, split:], x)):
        w, b = expert(norm(z), y, (0.4, 0.4, 0.07)[j])
        data[f'w{j}'] = w
        data[f'b{j}'] = b
    return data

def predict(d, x):
    split=d['w0'].shape[1]
    return [norm(z) @ d[f'w{j}'].T + d[f'b{j}'] for j, z in enumerate((x[:, :split], x[:, split:], x))]

def top2(s):
    ids = np.argsort(-s, axis=1, kind='stable')[:, :2]
    v = np.take_along_axis(s, ids, axis=1)
    return (ids[:, 0], ids[:, 1], v[:, 0] - v[:, 1])

def propose(s, e,*,classes=None):
    indices=np.arange(e[2].shape[1]) if classes is None else np.asarray(classes)
    if len(indices)!=e[2].shape[1] or len(np.unique(indices))!=len(indices) or indices.min()<0 or indices.max()>=s.shape[1]:
        raise ValueError("Invalid mapping")
    a, b, gap = top2(s)
    j, k, p = top2(e[2])
    m, _, h = top2(e[0])
    u, _, r = top2(e[1])
    common = np.isin(a,indices) & (indices[j] != a)
    for mode, flag in [('both', (m == j) & (u == j)), ('mean', m == j), ('either', (m == j) | (u == j)), ('joint', np.ones(len(a), bool))]:
        for runner in [True, False]:
            allow = common & flag & (b == indices[j] if runner else True)
            for bound, bar in itertools.product([0.3, 0.65, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 25.0], [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 23.0, 27.0, 32.0, 40.0, 50.0, 65.0, 80.0, 100.0]):
                mask = allow & (gap <= bound) & (p >= bar)
                yield (dict(mode=mode, runner=runner, limit=bound, minimum=bar), np.where(mask, indices[j], a))

__all__ = ['norm', 'expert', 'fit', 'predict', 'top2', 'propose']
