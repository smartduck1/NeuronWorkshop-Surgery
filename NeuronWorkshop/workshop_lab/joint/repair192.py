"""Preserve a measured linear response while changing a linked pair of weights."""
from __future__ import annotations
from workshop_core.common import require as need
import torch


def orient(W,n,up):
    """Read n output or input channels as rows."""
    need(W.ndim==2 and type(n)is int and 0<n<=W.shape[0 if up else 1],"Invalid channel count")
    return (W[:n] if up else W[:,:n].T).contiguous().float()


@torch.no_grad()
def compensate(before,after,partner,limit=4.,epsilon=1e-5,*,iterations=3):
    """Adjust the partner so after @ repaired approximates before @ partner.

    Use only identifiable directions, including for redundant rows. Bound
    relative parameter drift and check the *rounded* final response. Reject
    any irrecoverable target. Inputs stay untouched.
    """
    need(before.ndim==after.ndim==partner.ndim==2 and before.shape==after.shape and
        before.shape[1]==partner.shape[0]and min(*before.shape,*partner.shape)>0,"Different coordinates")
    need(0<epsilon<.01 and 0<limit<=10 and type(iterations)is int and iterations>=1,"Invalid bounds")
    need(all(t.is_floating_point()and torch.isfinite(t).all()for t in (before,after,partner)),"Bad weights")
    work=partner.device if partner.device.type!="mps"else "cpu"
    a,b,c=(t.to(device=work,dtype=torch.float64)for t in (before,after,partner))
    target=a@c
    norm=target.norm()
    need(torch.isfinite(norm)and norm>0,"Zero or invalid original response")
    prior=float((b@c-target).norm()/norm)
    best,post,size=partner.clone(),prior,0.
    rank=None
    if prior>epsilon:
        u,s,vh=torch.linalg.svd(b,full_matrices=False)
        keep=s>max(b.shape)*s.max()*torch.finfo(s.dtype).eps
        rank=int(keep.sum())
        need(rank>0,"No usable projection")
        right=vh[keep].T/s[keep]
        drive=u[:,keep].T
        current=c
        for _ in range(iterations):
            correction=right@(drive@(target-b@current))
            projected=(current+correction).to(partner.dtype)
            if not torch.isfinite(projected).all():break
            current=projected.double()
            error=float((b@current-target).norm()/norm)
            moved=float((current-c).norm()/c.norm())
            if moved<=limit and error<post:
                best=projected.to(partner).clone()
                post,size=error,moved
            if post<=epsilon:break
    need(post<=epsilon and size<=limit,"No repair inside the requested storage and drift bounds")
    return best,dict(before=prior,after=post,change=size,rank=rank,
                     modified=int((best!=partner).sum()))


__all__=['orient','compensate']
