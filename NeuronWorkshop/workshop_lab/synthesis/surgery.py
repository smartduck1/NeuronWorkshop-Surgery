"""Map a donor operator into host coordinates and test for collapse."""
from __future__ import annotations
import torch
import torch.nn.functional as F
import math

def need(test, msg):
    if not test:
        raise ValueError(msg)

def unit(a):
    return F.normalize(a.float(), dim=-1)

def sphere(a):
    x = a.float()
    return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-06)).half()

def writable(x, protected):
    if protected is None or len(protected) == 0:
        return x
    need(x.ndim == protected.ndim == 2 and x.shape[1] == protected.shape[1], 'different coordinates')
    need(torch.isfinite(protected).all() and x.is_floating_point() and protected.is_floating_point(),"Invalid guard rows")
    # Do not discard a legitimate low-amplitude protected direction on an absolute threshold.
    a=protected.to(x).double()
    a=a/a.norm(dim=1,keepdim=True).clamp_min(torch.finfo(a.dtype).tiny)
    _,s,v=torch.linalg.svd(a,full_matrices=False)
    q=v[s>s.max()*max(a.shape)*torch.finfo(s.dtype).eps].T
    free=x.double()-(x.double()@q)@q.T
    return free.to(x)

def inverse(x, protected, ridge):
    need(ridge > 0 and math.isfinite(ridge) and (len(x) > 0) and (x.ndim == 2) and torch.isfinite(x).all(), 'bad inverse inputs')
    z = writable(x, protected)
    need(z.norm() > 1e-05 * x.norm(), 'no available direction')
    if len(z)>z.size(1):
        k=z.T@z
        k.diagonal().add_(ridge)
        return torch.cholesky_solve(z.T,torch.linalg.cholesky(k)).T
    k=z@z.T
    k.diagonal().add_(ridge)
    return torch.cholesky_solve(z,torch.linalg.cholesky(k))

def transplant(donor, source, host, protected, *, ridge=0.01, scale=1.0, limit=50.0):
    """Return a matrix with shape [donor outputs, recipient inputs]. Rows are paired by sample, never by neuron index."""
    need(host.ndim == source.ndim == donor.ndim == 2 and len(host) == len(source) and (donor.shape[1] == source.shape[1]), 'unmatched donor and recipient')
    need(all((torch.isfinite(a).all() for a in [host, source, donor])), 'non-finite donor')
    target = source @ donor.T
    result = scale * (target.T @ inverse(host, protected, ridge))
    need(torch.isfinite(result).all() and result.abs().max() <= limit, 'unsafe transfer')
    return result

def density_rank(x):
    a = x.float() - x.float().mean(0)
    k = a @ a.T if a.shape[0] < a.shape[1] else a.T @ a
    return float(k.trace().square() / k.square().sum().clamp_min(1e-18))

def collapse(ref, out, *, min_ratio=0.45, gain_max=3.0, similar=0.9999):
    """Independent guard for degenerate states, exploding norms, and near-constant outputs."""
    need(out.shape == ref.shape and out.ndim == 2 and (len(out) > 1), 'collapse panel')
    if not torch.isfinite(ref).all() or not torch.isfinite(out).all():
        return {'blocked': True, 'flags': ['non-finite']}
    gain = float((out.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-08)).max())
    r0, r = (density_rank(ref), density_rank(out))
    chord = float(unit(out).mean(0).norm())
    flags = []
    if r < max(0.1, r0 * min_ratio):
        flags.append('rank')
    if gain > gain_max:
        flags.append('gain')
    if chord > similar:
        flags.append('constant')
    if (out.norm(dim=1) < 1e-08).any():
        flags.append('silent')
    return dict(blocked=bool(flags), flags=flags, rank=r, parent_rank=r0, max_gain=gain, mean_direction=chord)

def cycle(step, x, limit=5, eps=1e-05, cap=3.0):
    """Bounded iterative feedback. A repeated state never drives an infinite loop."""
    need(type(limit)is int and 1<=limit<=64 and math.isfinite(eps) and eps>=0 and math.isfinite(cap) and cap>0 and torch.isfinite(x).all(), 'invalid start')
    states = [x.clone()]
    reason = 'budget'
    for _ in range(limit):
        nxt = step(states[-1].clone())
        if nxt.shape != x.shape or not torch.isfinite(nxt).all() or nxt.norm() > cap * max(float(x.norm()), 1.0):
            reason = 'unsafe'
            break
        matches = [i for i, s in enumerate(states) if (s - nxt).norm() <= eps * max(float(s.norm()), 1.0)]
        if matches:
            reason = 'fixed point' if matches[-1] == len(states) - 1 else 'cycle'
            break
        states.append(nxt.clone())
    return (states, reason)

def rounded(x,*,storage=torch.bfloat16,compute=torch.float32):
    y=x.to(storage).to(compute)
    need(torch.isfinite(y).all(),"Nonfinite rounded tensor")
    return y

__all__ = ['unit', 'sphere', 'writable', 'inverse', 'transplant', 'density_rank', 'collapse', 'cycle', 'rounded']
