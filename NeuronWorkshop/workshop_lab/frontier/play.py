"""Apply per-example readout changes to a batch of hidden activations and logits."""
from __future__ import annotations
import torch

def apply_rows(hidden, logits, rows, matrices):
    if hidden.size(0) != len(matrices):
        raise ValueError('Greedy, unexpanded batches only')
    rows=torch.as_tensor(rows,device=logits.device)
    if (hidden.ndim!=3 or matrices.ndim!=3 or logits.ndim!=3 or
        rows.dtype not in (torch.int32,torch.int64)or rows.ndim!=1 or not len(rows)or
        rows.unique().numel()!=len(rows)or int(rows.min())<0 or int(rows.max())>=logits.shape[-1]
        or matrices.shape[1:]!=(len(rows),hidden.shape[2])or logits.shape[:2]!=hidden.shape[:2]):
        raise ValueError("Incompatible readout edits")
    correction = torch.bmm(hidden, matrices.to(hidden).transpose(1, 2)).to(logits)
    if not torch.isfinite(correction).all():raise ValueError("Nonfinite correction")
    return logits.index_add(-1, rows, correction)

__all__ = ['apply_rows']
