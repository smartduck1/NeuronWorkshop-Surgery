"""Fit a matrix in the selected controller space, with protection and edit pressures learned from trajectories."""
from __future__ import annotations
import math

from workshop_lab.chain.q4_trace import check
import numpy as np

def match_b(b0, b1, a, positive, negative, weight=1.0, ridge=0.005, strength=1.0):
    """Ridge solution for transforming the shared A-projection into a B update.
    Targets can overlap. Report measured residuals on both sets, never claim exact preservation.
    """
    check(b0.shape == b1.shape and a.shape[0] == b0.shape[1] and (a.ndim==2 and a.shape[1]>0), 'incompatible controller')
    check(weight > 0 and ridge > 0 and (0 < strength <= 2), 'invalid solve')

    def project(groups):
        vals = []
        for x, w in groups:
            h = np.asarray(x, dtype=np.float64).reshape(-1,a.shape[1]) @ a.T
            norm = np.linalg.norm(h, axis=1, keepdims=True)
            check(len(h) > 0 and w > 0 and np.isfinite(norm).all(), 'invalid gate')
            vals.append(h / np.maximum(norm, 1e-09) * math.sqrt(w / len(h)))
        return np.vstack(vals)
    g, p = map(project, (positive, negative))
    boost = g.T @ g
    mat = boost + weight * (p.T @ p) + ridge * np.eye(a.shape[0])
    delta = b1.astype(float) - b0
    update = strength * delta @ np.linalg.solve(mat, boost).T
    out = (b0 + update).astype('<f4')
    check(np.isfinite(out).all(), 'controller overflow')

    def rel(x, y):
        return float(np.linalg.norm(x) / max(1e-09, np.linalg.norm(y)))
    stats = dict(movement=rel(out - b0, b0), gain_error=rel((out - b1) @ g.T, delta @ g.T), leak=rel((out - b0) @ p.T, delta @ p.T))
    return (out, stats)

def fit(weights, inputs, pins, tail, weight, ridge, strength, *,wiring):
    d = weights.left.copy()
    stats = {}
    for name,(source,companion) in wiring.items():
        pos = []
        neg = []
        for k, (data, old, n) in inputs.items():
            x = data[source]
            y = x[max(0, n - tail):n]
            (neg if old else pos).append((y, 8.0 if old and k in pins else 1.0))
        a = weights.left[companion]
        d[name], stats[name] = match_b(weights.left[name], weights.right[name], a, pos, neg, weight, ridge, strength)
    weights.verify(d)
    return (d, stats)

__all__ = ['match_b', 'fit']
