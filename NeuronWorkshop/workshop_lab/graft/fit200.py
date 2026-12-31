"""Measure response strength on a chosen development sample before grafting projections."""
from __future__ import annotations
def activations(mlp,h,*,forward=None,samples=None):
    """Measure median response magnitude from actual outputs, including bias and model-specific scaling."""
    import torch
    if samples is not None and (type(samples)is not int or samples<1):raise ValueError("Invalid sample count")
    p=next(mlp.parameters(),None)
    x=h[:samples] if samples is not None else h
    value=(forward or (lambda m,x:m(x)))(mlp,x.to(p) if p is not None else x)
    if not isinstance(value,torch.Tensor) or value.ndim<2 or not value.numel() or not torch.isfinite(value).all():
        raise ValueError("Supply a forward function returning a finite tensor")
    return value.float().norm(dim=-1).median()

__all__ = ['activations']
