"""Calibrate the compact checkpoint on screening data and handle invalid frame lengths."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from workshop_lab.speech.confirm import require

def temperature(p, y):
    p,y=np.asarray(p),np.asarray(y)
    require("Invalid labels or scores",p.ndim==2 and p.shape[1]>1 and y.shape==(len(p),) and y.size>0 and
          y.dtype.kind in "iu" and y.min()>=0 and y.max()<p.shape[1] and p.min()>=0)
    require('Nonfinite input', np.isfinite(p).all() and len(y) == len(p) and np.allclose(p.sum(1), 1, atol=1e-05))
    logits = np.log(np.maximum(p.astype('d'), 1e-32))

    def loss(t):
        q = softmax(logits / t, axis=1)
        return -np.log(q[np.arange(len(y)), y]).mean()
    choice = minimize_scalar(loss, bounds=(0.5, 2.0), method='bounded')
    return dict(temperature=float(choice.x), nll_before=float(loss(1.0)), nll_after=float(choice.fun))

def stabilize(raw,temp,**options):
    from workshop_core.graph import temperature_graph
    return temperature_graph(raw,temp,**options)


def bounded_temperature(p, y, original):
    """Fit one temperature subject to a screening budget for high-confidence mistakes."""
    target = temperature(p, y)
    require('Wrong baseline', original.shape == p.shape and np.isfinite(original).all())

    def high(q):
        return int(((q.max(1) > 0.9) & (q.argmax(1) != y)).sum())
    budget = high(original)
    z = np.log(np.maximum(p.astype('d'), 1e-32))
    for value in np.arange(np.ceil(target['temperature'] * 200), 401) / 200:
        q = softmax(z / value, axis=1)
        if high(q) <= budget:
            return dict(temperature=float(value), budget=budget, high_errors=high(q), threshold=0.9, nll_before=target['nll_before'], nll_after=float(-np.log(q[np.arange(len(y)), y]).mean()))
    raise ValueError('No allowed temperature satisfied the screen')

__all__ = ['temperature', 'stabilize', 'bounded_temperature']
