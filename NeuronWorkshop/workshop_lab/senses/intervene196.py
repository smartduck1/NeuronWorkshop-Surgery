"""Project an activation edit away from protected directions and check actual stored arithmetic."""
from __future__ import annotations
from workshop_core.common import require as need
import torch
from contextlib import contextmanager


@torch.no_grad()
def protected_edit(weight, requests, wanted, anchors, ridge=2.0, limit=0.4, *, tolerance=1e-4):
    """Return an additive update only if it improves fit in the storage dtype.

    Test scaled candidates after casting the update and adding it to the
    stored parent. An infeasible or entirely rounded-away edit raises. Anchor
    drift is an absolute bound on the supplied feature directions.
    """
    need(0<limit<=1 and 0<ridge<float("inf")and 0<=tolerance<float("inf"),"Unbounded edit")
    tensors=weight,requests,wanted,anchors
    need(all(z.ndim==2 and torch.isfinite(z).all()for z in tensors)and weight.is_floating_point()
         and weight.numel()and len(requests),"Invalid data")
    work=weight.device if weight.device.type!="mps"else "cpu"
    w,x,y,a=[z.to(device=work,dtype=torch.double)for z in tensors]
    need(a.shape[1]==x.shape[1]==w.shape[1]and y.shape==(len(x),len(w)),"Dimension mismatch")
    need(w.norm()>0,"A relative budget requires nonzero baseline weights")
    if len(a):
        _,s,v=torch.linalg.svd(a,full_matrices=False)
        basis=v[s>s.max()*1e-9]
        d=x-x@basis.T@basis
    else:d=x
    residual=y-x@w.T
    before=float(residual.square().mean())
    need(before>0 and torch.isfinite(residual).all(),"No finite residual to improve")
    if len(d)<=d.shape[1]:
        gram=d@d.T
        gram.diagonal().add_(ridge)
        change=torch.linalg.solve(gram,residual).T@d
    else:
        gram=d.T@d
        gram.diagonal().add_(ridge)
        change=torch.linalg.solve(gram,d.T@residual).T
    change=change*min(1.,limit*float(w.norm())/max(1e-30,float(change.norm())))
    best=None
    for factor in (1.,.95,.875,.75,.5,.25,.125,.0625,.03125,.015625):
        update=(factor*change).to(weight)
        actual=(weight+update).to(w)-w
        if not torch.isfinite(actual).all():continue
        relative=float(actual.norm()/w.norm())
        drift=float((a@actual.T).abs().max())if len(a)else 0.
        score=float((residual-x@actual.T).square().mean())
        if not (0<relative<=limit and drift<=tolerance and score<before):continue
        if best is not None and score>=best[1]["fit_after"]:continue
        best=(update,dict(relative_norm=relative,max_anchor_drift=drift,fit_before=before,
                  fit_after=score,rank=int(torch.linalg.matrix_rank(actual)),factor=factor,
                  changed=int(actual.count_nonzero())))
    need(best is not None,"No improving stored edit within anchor and norm bounds")
    return best


@contextmanager
def temporary(module,name,change):
    """Apply one frozen dense perturbation and restore the actual parameter in a finally block."""
    weight=module.get_parameter(name)
    need(not weight.requires_grad and weight.shape==change.shape and weight.is_floating_point()
         and torch.isfinite(change).all(),"Unsafe change")
    backup=weight.detach().clone()
    try:
        with torch.no_grad():
            weight.copy_(backup+change.to(backup))
            need(torch.isfinite(weight).all(),"Unstable parameters")
        yield
    finally:
        with torch.no_grad():weight.copy_(backup)
        need(torch.equal(weight,backup),"Rollback failed")


__all__=["protected_edit","temporary"]
