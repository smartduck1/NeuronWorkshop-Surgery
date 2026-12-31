"""Fit output directions from a sample matrix and continuous targets."""
from __future__ import annotations
import math
import torch


def solve(x,y,lam):
    """Use the smaller of the primal and dual systems. Return feature-by-output coefficients."""
    if (x.ndim!=2 or not x.numel()or y.ndim not in (1,2)or len(y)!=len(x)or not y.numel()
        or not math.isfinite(lam)or lam<=0 or not torch.isfinite(x).all()or not torch.isfinite(y).all()):
        raise ValueError("Choose aligned finite matrices and positive regularization")
    work=x.device if x.device.type!="mps"else "cpu"
    a=x.to(device=work,dtype=torch.double)
    b=y.to(a)
    if a.shape[0]<a.shape[1]:
        gram=a@a.T
        gram.diagonal().add_(lam)
        c=a.T@torch.linalg.solve(gram,b)
    else:
        gram=a.T@a
        gram.diagonal().add_(lam)
        c=torch.linalg.solve(gram,a.T@b)
    result=c.to(device=x.device,dtype=torch.float)
    if not torch.isfinite(result).all():raise ValueError("Unstable ridge solution")
    return result


__all__=["solve"]
