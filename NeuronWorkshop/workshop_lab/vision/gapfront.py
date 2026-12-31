"""Interpolate named weight groups safely and evaluate a temporary model in place."""
from __future__ import annotations

from contextlib import contextmanager
import numpy as np
import torch
from workshop_lab.vision.vision_inputs import check


def _plan(model,groups,coeff,base,target):
    check(groups and len(groups)==len(coeff) and all(0<=w<=1 and np.isfinite(w) for w in coeff),
          "Invalid interpolation")
    state=model.state_dict()
    pending={}
    touched=set()
    for key,t in zip(groups,coeff,strict=True):
        for k in groups[key]:
            check(k in state and k in base and k in target and k not in pending,"Missing or overlapping weight")
            dest=state[k]
            check(dest.layout==torch.strided and dest.numel()and dest.device.type!="meta","Use dense stored tensors")
            check(all(a[k].shape==dest.shape and a[k].dtype==dest.dtype for a in (base,target)),"Invalid tensor layout")
            storage=(dest.device,dest.untyped_storage().data_ptr())
            check(storage not in touched,"Group tied tensors explicitly before editing")
            touched.add(storage)
            if t==0 or t==1:
                updated=(target if t else base)[k].detach().to(dest).clone()
            else:
                check(dest.is_floating_point(),"Use only endpoints for integer buffers")
                updated=torch.lerp(base[k].detach().to(dest),target[k].detach().to(dest),float(t))
            check(torch.isfinite(updated).all(),"Nonfinite result")
            pending[k]=(dest,dest.detach().clone(),updated)
    check(pending,"No weights selected")
    for name,x in state.items():
        if name not in pending and torch.is_tensor(x) and x.device.type!="meta" and x.layout==torch.strided:
            check((x.device,x.untyped_storage().data_ptr())not in touched,"An unselected tensor shares storage")
    return pending


@torch.no_grad()
def _write(replacements,which):
    for row in replacements.values():
        row[0].copy_(row[which])


def apply(model,groups,coeff,base,target):
    """Edit the supplied model after checking every group. Use trial for automatic restoration."""
    plan=_plan(model,groups,coeff,base,target)
    try:_write(plan,2)
    except BaseException:
        _write(plan,1)
        raise


@contextmanager
def trial(model,groups,coeff,base,target):
    """Restore the touched values on normal or exceptional exit. Keep the model exclusive."""
    plan=_plan(model,groups,coeff,base,target)
    try:
        _write(plan,2)
        yield model
    finally:
        _write(plan,1)


def recipes(n):
    names = list(n)
    check(names and len(names)==len(set(names)),'Choose distinct groups')
    n=names
    seen = set()
    for mask in [0, (1 << len(n)) - 1]:
        vals = (float(mask > 0),) * len(n)
        seen.add(vals)
        yield vals
    for mask in range(len(n)):
        coeff = tuple((float(i == mask) for i in range(len(n))))
        if coeff not in seen:
            yield coeff
            seen.add(coeff)
    for depth in (len(n) - 1, max(1, len(n) // 2), 1):
        for scale in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
            for final in (0.0, scale * 0.5, scale):
                v = tuple((final if k == 'head' else scale if i < depth else scale * 0.25 for i, k in enumerate(names)))
                if v not in seen:
                    yield v
                    seen.add(v)
    for j in range(len(n)):
        for step in (0.25, 0.5, 0.75):
            for floor in (0.0, 0.25, 0.5):
                v = tuple((step if i == j else floor for i in range(len(n))))
                if v not in seen:
                    yield v
                    seen.add(v)

__all__ = ['apply', 'trial','recipes']
