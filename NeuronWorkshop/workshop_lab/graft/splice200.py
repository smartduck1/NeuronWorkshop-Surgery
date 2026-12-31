"""Identify MLP tensors, rank proposed links and score effects on a selected split."""
from __future__ import annotations
import torch
def refs(mlp,*,names=None):
    """Get explicit parameters or discover ordinary dense projections and optional scale buffers."""
    items={**dict(mlp.named_parameters()),**dict(mlp.named_buffers())}
    if names is None:
        canonical=["gate_proj.weight","up_proj.weight","down_proj.weight"]
        if all(k in items for k in canonical):
            names=canonical+[k for k in ("suv_gate","suv_up")if k in items]
        else:names=[k for k,v in mlp.named_parameters()if v.ndim==2]
    if not names or len(set(names))!=len(names)or any(k not in items for k in names):
        raise ValueError("Choose distinct, named projections")
    return [items[k]for k in names]

def rank(z, y):
    return round(float((z.argmax(1) == y.argmax(1)).float().mean()), 4)

def score(pred, ids, d, split, *, width=2):
    truth=d[split+'_target'].to(ids.device)
    if pred.ndim!=1 or ids.ndim!=1 or not len(pred)or truth.shape!=pred.shape or truth.min()<0 or truth.max()>=len(ids)or ids.unique().numel()!=len(ids)or type(width)is not int or width<1 or len(pred)%width:
        raise ValueError('Choose complete matched groups with distinct class IDs')
    pred=pred.to(ids.device)
    right = pred == ids[truth]
    return dict(hits=int(right.sum()), pairs=int(right.reshape(-1, width).all(1).sum()), n=len(pred), class_word=int(torch.isin(pred, ids).sum()))

__all__ = ['refs', 'rank', 'score']
