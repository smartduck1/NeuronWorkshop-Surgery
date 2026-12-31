"""Capture speech activations and fit a weighted linear map on example matrices."""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F
W1, B1, W2, B2 = ('net.1.weight', 'net.1.bias', 'net.4.weight', 'net.4.bias')

def activations(w, raw):
    m, s = raw.float().chunk(2, -1)
    x = (torch.cat((m, s.clamp_min(0.001)), -1) - w['mu']) / w['sd']
    h = F.gelu(F.linear(x, w[W1], w[B1]))
    return {'input': x, 'unit': F.normalize(x, dim=-1) * math.sqrt(x.size(-1)), 'hidden': h, 'base': F.linear(h, w[W2], w[B2])}

def matrix_fit(x, y, n, weights):
    if x.ndim!=2 or y.shape!=(len(x),) or weights.shape!=y.shape or y.numel()==0 or len(y.unique())!=n or not torch.isfinite(weights).all() or (weights<=0).any() or not torch.isfinite(x).all():
        raise ValueError("Supply positive weights and examples of every class")
    y = F.one_hot(y, n).float().to(x.device)
    weights=weights.to(x.device)
    weights = weights.float() / weights.float().mean()
    z = x.float()
    gram = torch.zeros((x.size(1), x.size(1)), dtype=torch.double,device=x.device)
    rhs = torch.zeros((x.size(1), n), dtype=torch.double,device=x.device)
    for i in range(0, len(x), 4096):
        b = z[i:i + 4096].double()
        w = b.T * weights[i:i + 4096].double()
        gram.addmm_(w, b)
        rhs.addmm_(w, y[i:i + 4096].double())
    return (gram / weights.sum(), rhs / weights.sum(), (y.double() * weights[:, None]).sum(0) / weights.sum())

def solve(stats, mode, ridge):
    second, cross, priors = stats
    mean = cross.sum(1)
    mu = cross / priors[None, :]
    if mode == 'lda':
        cov = second - cross @ mu.T
        rhs = mu
    elif mode == 'ridge':
        cov = second - mean[:, None] * mean[None, :]
        rhs = cross - mean[:, None] * priors[None, :]
    else:
        raise ValueError(mode)
    cov.diagonal().add_(ridge * cov.diagonal().mean())
    mat = torch.cholesky_solve(rhs, torch.linalg.cholesky(cov))
    if mode == 'lda':
        bias = -0.5 * (mat * mu).sum(0)
    else:
        bias = priors - mean @ mat
    return ((mat - mat.mean(1, keepdim=True)).T.contiguous().float(), (bias - bias.mean()).float())

__all__ = ['activations', 'matrix_fit', 'solve']
