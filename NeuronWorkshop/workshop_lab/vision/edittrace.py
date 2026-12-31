"""Find the first checkpoint, persistent onset and recovery for each case."""
from __future__ import annotations
import collections
import numpy as np
from workshop_lab.vision.vision_inputs import read
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import digest
import workshop_lab.vision.paperfit as paper

def chain(folder, kind):
    check(kind in ['paper', 'gap'], 'unknown trial')
    f = 'weight' if kind == 'paper' else 'weights'
    g = 'rows' if kind == 'paper' else 'scores'
    path = folder / 'plan.json'
    plan = read(path)
    identity = digest(path)
    selected = read(folder / 'selection.json')
    parent = plan.get('parent')
    steps = []
    check(plan.get('epochs', 0) >= 1, 'expected an epoch run')
    for step in range(1, plan['epochs'] + 1):
        tag = 'e%03d' % step
        card = folder / (tag + '.json')
        now = read(card)
        w = folder / (tag + '.safetensors')
        data = folder / (tag + '.npy')
        check(now['plan'] == identity and now['epoch'] == step and (now['file'] == w.name), 'epoch identity changed')
        check(now['parent'] == parent, 'broken ancestry')
        check(digest(w) == now[f] and digest(data) == now[g], 'changed checkpoint or scores')
        steps.append(dict(name=tag, weight=now[f], previous=parent, observations=now[g], header=digest(card)))
        parent = now[f]
    k = selected.get('epoch')
    check(type(k) is int and 1 <= k <= len(steps) and (selected == read(folder / (steps[k - 1]['name'] + '.json'))), 'selection is not an epoch of this run')
    return (plan, k, steps)

def gaploss(z, y, axis):
    check(z.shape == y.shape and np.isfinite(z).all(), 'gap output structure')
    fp = ((z > 0) & (y == 0)).sum(1)
    fn = ((z <= 0) & (y == 1)).sum(1)
    if axis == 'extra':
        return fp
    if axis == 'missed':
        return fn
    check(axis == 'gaps', 'choose gaps, extra or missed')
    return fp + fn

def paintloss(z, axis, *, shape=(64,192)):
    check(z.ndim == 2 and z.shape[1] == len(paper.KEYS) and np.isfinite(z).all() and (z.min() >= 0), 'invalid paper readout')
    key, scale = {'mae': ('mae', 255.0), 'residual': ('residual', 100.0), 'missed': ('lost', 100.0), 'damage': ('moved', 100.0), 'outside': ('off_change', 255.0)}[axis]
    return z[:, paper.KEYS.index(key)].astype('f8') * (scale / paper.area(shape))

def counts(audit):
    diff = audit['cases']

    def histogram(label):
        return dict(sorted(collections.Counter((d[label] for d in diff.values() if d[label] is not None)).items()))
    return dict(ever_worse=histogram('first_harm'), still_worse=histogram('current_since'), recovered=sum((bool(d['recoveries']) for d in diff.values())), crossed_multiple_times=sum((bool(d['volatile']) for d in diff.values())))

def summarize(result):
    return dict(final=result['steps'][-1]['base'], onsets=counts(result), root=result['root'])

__all__ = ['chain', 'gaploss', 'paintloss', 'counts', 'summarize']
