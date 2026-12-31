"""Fit static and input-dependent edits to selected rows from compact logit constraints."""
from __future__ import annotations
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F
from workshop_lab.frontier.capture import layers

def ridge(x, y, lam):
    from .scale import solve
    return solve(x,y.reshape(len(x),-1),lam)

def gate_fit(fit, val):
    target = (fit['y'] >= 0).float()
    dev = val['y'] >= 0
    best = None
    if not bool(dev.any() and (~dev).any() and target.any() and (target==0).any()):raise ValueError("Need both active and inactive rows")
    for i in layers(fit,val):
        a, b = (fit['e' + str(i)], val['e' + str(i)])
        for lam in (0.01, 0.1, 1.0):
            gate = ridge(a, target, lam).flatten()
            z = b @ gate
            threshold = max(0.45, float(z[~dev].max()) + 0.03)
            hits = int((z[dev] >= threshold).sum())
            gap = float(z[dev].min() - z[~dev].max())
            key = (hits, gap)
            if best is None or key > best[0]:
                best = (key, gate, i, threshold)
    key, g, i, t = best
    return ({'gate': g, 'gate_layer': torch.tensor(i), 'cutoff': torch.tensor(t)}, dict(hits=key[0], min_gap=key[1], layer=i, threshold=t))

def activation(s, obs):
    return obs['e' + str(int(s['gate_layer']))] @ s['gate'] >= s['cutoff']

def logits(data):
    return torch.cat([data['logits'], data['other'].unsqueeze(-1)], 2)

def optimize(z, base, target, margin, penalty):
    """Convex squared hinge. The last logit represents every unedited competitor."""
    if len(z) != len(target) or base.ndim!=2 or base.shape[1]<2 or base.shape[0]!=len(z) or target.shape!=(len(z),) or target.max()>=base.shape[1]-1 or (not 0 < penalty) or (not 0 < margin):
        raise ValueError('Bad shape, margin or penalty')
    count=base.shape[1]-1
    device=z.device
    z=z.detach().cpu().double().contiguous()
    base=base.detach().cpu()
    target=target.detach().cpu()
    label = target.clamp_min(0)
    rows = torch.arange(len(z))
    other = target < 0
    is_pos = (~other).double()[:, None]
    weight = 1 - is_pos
    mask = 1 - F.one_hot(label,count+1).double()
    scores = base.double()

    def objective(flat):
        w = torch.from_numpy(flat).view(count,-1)
        d = z @ w.T
        v = scores + F.pad(d, (0, 1))
        violation = (v - v[rows, label, None] + margin).clamp_min(0) * mask * is_pos
        loss = violation.square().sum() + 0.8 * (weight * d.square()).sum()
        grad = (violation - F.one_hot(label,count+1) * violation.sum(1, keepdim=True))[:, :count] + 0.8 * weight * d
        return (float(0.5 * (w.square().sum() + penalty * loss)), (w + penalty * grad.T @ z).numpy().ravel())
    result = minimize(objective, np.zeros(count*z.size(1)), method='L-BFGS-B', jac=True, options=dict(maxiter=200, ftol=1e-09, maxcor=12))
    if not np.isfinite(result.fun):
        raise ArithmeticError('Nonfinite objective')
    return (torch.from_numpy(result.x.copy()).view(count,-1).float().to(device), int(result.nit), bool(result.success))

def delta(state, obs):
    d = obs['x'] @ state['D'].T
    if 'E' in state:
        e = obs['e' + str(int(state['language_layer']))]
        d = d + ((e - state['center']) @ state['E'].T)[:, None, :] * (obs['x'] @ state['phase'])[:, :, None]
        d = d * activation(state, obs)[:, None, None]
    return d

__all__ = ['ridge','gate_fit','activation','logits','optimize','delta']
