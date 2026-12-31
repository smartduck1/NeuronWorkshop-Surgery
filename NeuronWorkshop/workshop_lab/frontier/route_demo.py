"""Test direct class-row changes on caller-supplied logits."""
from __future__ import annotations
CODES = ['7', '8', '9']

def change_rows(model, rows, A, B, *, path="lm_head", inplace=False):
    """Return a copy with selected class rows adjusted. Native models are unchanged by default."""
    import copy
    import torch
    host=model if inplace else copy.deepcopy(model)
    parts=path.split(".")
    parent=host.get_submodule(".".join(parts[:-1])) if len(parts)>1 else host
    original=getattr(parent,parts[-1])
    clone=copy.deepcopy(original)
    w=clone.weight
    ids=torch.as_tensor(rows,device=w.device)
    if ids.ndim!=1 or not len(ids) or ids.dtype not in (torch.int32,torch.int64) or int(ids.min())<0 or int(ids.max())>=len(w) or ids.unique().numel()!=len(ids):
        raise ValueError("Choose valid distinct readout rows")
    with torch.no_grad():
        delta=(B.float()@A.float()).to(w)
        if delta.shape!=(len(ids),w.shape[1]) or not torch.isfinite(delta).all():
            raise ValueError("Incompatible or nonfinite row factors")
        clone.weight.index_add_(0,ids.long(),delta)
        if not torch.isfinite(w).all()or torch.equal(original.weight,w):
            raise ValueError("No valid row change survived storage")
    setattr(parent,parts[-1],clone)
    return host

def classify(logits, labels):
    return int((logits.argmax(1) == labels).sum())

def groups(prefix, triples):
    return [prefix + t for triple in triples for t in triple]

__all__ = ['change_rows', 'classify', 'groups']
