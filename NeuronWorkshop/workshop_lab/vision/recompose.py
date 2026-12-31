"""Recompose measured vision changes in subsets and identify regressions against earlier predictions."""
from __future__ import annotations
import math
import numpy as np
import torch
from workshop_lab.vision.vision_inputs import check
import workshop_lab.vision.paperfit as paper

def group(kind, k):
    names = k.split('.')
    return '.'.join(names[:2] if kind == 'gap' and names[0] == 'blocks' else names[:1])

def changes(kind, x, y):
    a = x.state_dict()
    b = y.state_dict()
    check(list(a) == list(b), 'different tensors')
    groups = {}
    density = {}
    for k in a:
        check(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, 'incompatible tensor')
        if not a[k].is_floating_point():
            continue
        check(torch.isfinite(a[k]).all() and torch.isfinite(b[k]).all(), 'nonfinite tensor')
        old = a[k].double()
        new = b[k].double()
        delta = new - old
        if not torch.count_nonzero(delta):
            continue
        name = group(kind, k)
        groups.setdefault(name, []).append(k)
        aa = float(old.square().sum())
        bb = float(new.square().sum())
        dd = float(delta.square().sum())
        units = delta.numel()
        s = delta.square().flatten().sort(descending=True).values.cumsum(0)
        density[k] = dict(group=name, values=units, nonzero=int(new.count_nonzero()), moved=int(delta.count_nonzero()), l2=math.sqrt(dd), relative=math.sqrt(dd / aa) if aa else None, energy90=int(torch.searchsorted(s, 0.9 * dd)) + 1 if dd else 0, cosine=float((old * new).sum()) / math.sqrt(aa * bb) if aa * bb else None)
    check(groups, 'empty group selection')
    return (groups, density)

def apply(net, groups, mask, prev, a, b):
    from .gapfront import apply as interpolate
    check(all(type(v)is int and 0<=v<1<<len(groups)for v in (mask,prev)), "Invalid mask")
    active={k:keys for i,(k,keys)in enumerate(groups.items())if (mask^prev)&1<<i}
    if active:interpolate(net,active,[int(bool(mask&1<<i))for i,k in enumerate(groups)if k in active],a,b)

def subset(x, meta, count):
    if not count:
        return np.arange(len(x))
    check(0 < count <= len(x), 'bad sample size')
    return np.array(sorted(np.random.default_rng(731809).choice(len(x), count, False)))

def losses(kind, z, *, shape=(64,192)):
    safe = lambda a, b: a / np.maximum(b, 1)
    if kind == 'gap':
        additions, misses, total = z.transpose(2, 0, 1)
        return {'all': additions + misses, 'add': additions, 'miss': misses, 'sentence': (additions + misses > 0).astype('f')}
    v = dict(zip(paper.KEYS, z.transpose(2, 0, 1), strict=True))
    area = paper.area(shape)
    background = v['off_change'] * (255.0 / area)
    missed = v['lost'] * (100.0 / area)
    residue = v['residual'] * (100.0 / area)
    damage = v['moved'] * (100.0 / area)
    mae = v['mae'] * (255.0 / area)
    return {'all': mae, 'residual': residue, 'missed': missed, 'damage': damage, 'outside': background}

__all__ = ['group', 'changes', 'apply', 'subset', 'losses']
