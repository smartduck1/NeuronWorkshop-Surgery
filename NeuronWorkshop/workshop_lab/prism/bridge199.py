"""Build a linear bridge between specified feature spaces."""
from __future__ import annotations
import torch

def linear(x, y, lam):
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y)or not len(x) or y.device!=x.device or not 0<lam<float("inf"):
        raise ValueError("Use paired matrices on one device and a positive finite regularizer")
    a = x.double()
    mid = a.mean(0)
    b = y.double()
    target = b.mean(0)
    a = a - mid
    if not torch.isfinite(a).all()or not torch.isfinite(b).all():raise ValueError("Nonfinite feature rows")
    if a.shape[1]<=len(a):
        gram=a.T@a
        gram.diagonal().add_(lam)
        w=torch.linalg.solve(gram,a.T@(b-target)).T
    else:
        gram=a@a.T
        gram.diagonal().add_(lam)
        w=torch.linalg.solve(gram,b-target).T@a
    return (w.float().contiguous(), (target - w @ mid).float().contiguous())

__all__ = ['linear']
