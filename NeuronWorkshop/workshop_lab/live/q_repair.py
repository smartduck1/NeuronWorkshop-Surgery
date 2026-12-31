"""Fit a protected low-rank correction on supplied activations and reject infeasible directions."""
from __future__ import annotations
import numpy as np
from workshop_lab.chain.q4_trace import check
from workshop_lab.live.q_native import rounded

class FitRejected(ValueError):
    """A local proposal cannot be represented within the stored movement bound."""

def unit(x):
    x = np.asarray(x, np.float64)
    check(x.ndim == 2 and len(x) > 0 and np.isfinite(x).all(), 'invalid features')
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)

def fit_factor(a, b, c, d, p, g, *, strength=1.0, ridge=3e-05, quantize=rounded,max_protected=1.e-3,max_movement=2.,min_gain=0.):
    """Rank stays fixed. Fit A alone using B's column space and the nullspace of protected keys."""
    a, b, c, d = [np.asarray(t, np.float64) for t in (a, b, c, d)]
    p, g = (unit(p), unit(g))
    check(all((np.isfinite(t).all() for t in (a, b, c, d))) and 0 < strength <= 2 and (ridge > 0), 'invalid parameters')
    check(a.ndim==b.ndim==c.ndim==d.ndim==2 and b.shape[1]==len(a) and d.shape[1]==len(c)
          and len(b)==len(d)>0 and a.shape[1]==c.shape[1]==p.shape[1]==g.shape[1]>0,"mismatched factors or keys")
    check(0<=max_protected and max_movement>0 and 0<=min_gain<1 and
          np.isfinite([max_protected,max_movement,min_gain,ridge]).all(),"invalid stored tolerances")
    _, s, vt = np.linalg.svd(p, full_matrices=False)
    basis = vt[s > max(s[0] * 1e-05, 1e-08)]
    residual = g - g @ basis.T @ basis
    u, r, v = np.linalg.svd(residual, full_matrices=False)
    if r[0] <= 1e-05:
        raise FitRejected('gain lies in protected span')
    goal = d @ (c @ g.T)
    latent = np.linalg.lstsq(b, goal, rcond=1e-05)[0]
    update = (latent - a @ g.T) @ u * (r / (r * r + ridge)) @ v
    raw = a + strength * update
    cooked = np.asarray(quantize(raw), "<f4").astype(float)
    check(cooked.shape==raw.shape,"storage conversion changed shape")

    def norm(x):
        return float(np.linalg.norm(x))

    def ratio(x, y):
        return norm(x) / max(1e-12, norm(y))

    def metrics(z):
        return dict(protected=ratio(b @ ((z - a) @ p.T), b @ (a @ p.T)), remaining=ratio(b @ (z @ g.T) - goal, b @ (a @ g.T) - goal), movement=ratio(z - a, a))
    stats = dict(keys=[len(p), len(g)], protected_rank=len(basis), gain_rank=int(np.sum(r > 0.0001)), ideal=metrics(raw), stored=metrics(cooked))
    if not (np.isfinite(cooked).all() and stats["stored"]["movement"]<max_movement):
        raise FitRejected('excessive operator movement')
    if stats["stored"]["protected"]>max_protected:raise FitRejected("protected error after storage")
    if not stats["stored"]["remaining"]<1-min_gain or norm(b@(a@g.T)-goal)<=1.e-12:
        raise FitRejected("no measured gain after storage")
    return (cooked.astype('<f4'), stats)

__all__ = ['FitRejected', 'unit', 'fit_factor']
