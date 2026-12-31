"""Compile a small, explicit classification head on frozen local encoder activations."""
from __future__ import annotations

def fit_head(x, labels, classes, ridge):
    """Dual ridge. Factor out the constant class direction to store at most C-1 modes."""
    import torch
    if x.ndim != 2 or labels.shape != (len(x),) or (not torch.isfinite(x).all()) or (not 0 < ridge < float('inf')):
        raise ValueError('Invalid features, labels or ridge')
    if classes < 2 or set(labels.tolist()) != set(range(classes)):
        raise ValueError('Provide examples of every class')
    labels=labels.to(device=x.device,dtype=torch.long)
    x = x.double()
    center = x.mean(0)
    z = x - center
    y = torch.nn.functional.one_hot(labels, classes).double()
    avg = y.mean(0)
    w = torch.linalg.solve(z @ z.T + ridge * torch.eye(len(x), dtype=z.dtype,device=z.device), y - avg)
    u, s, v = torch.linalg.svd(z.T @ w, full_matrices=False)
    k = min(classes - 1, int((s > s[0] * 1e-10).sum()))
    if k == 0:
        raise ValueError('Degenerate features')
    return dict(center=center.float(), A=u[:, :k].T.float().contiguous(), B=(v[:k].T * s[:k]).float().contiguous(), bias=avg.float())

def predict(head, x):
    return (x.to(head['center']) - head['center']) @ head['A'].T @ head['B'].T + head['bias']

__all__ = ['fit_head', 'predict']
