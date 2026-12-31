"""Project a proposed edit to preserve selected old and new activation responses."""
from __future__ import annotations
from workshop_core.common import require as need
import torch


@torch.no_grad()
def constrained(delta,freeze,retain,*,base=None,objective="nearest",tolerance=2e-5,rounds=5):
    """Keep the candidate response on retain, and the original response on freeze.

    The nearest objective preserves all unconstrained components of the
    proposal. The minimum objective removes them. Provide base to verify the
    actual rounded addition. Reject conflicting constraints or an unachievable
    storage tolerance. This checks linear responses, not full-model answers.
    """
    need(objective in ("nearest","minimum")and 0<=tolerance<float("inf")and type(rounds)is int
         and rounds>0,"Invalid constraints")
    need(all(x.ndim==2 and x.shape[1]==delta.shape[1] and torch.isfinite(x).all()for x in (delta,freeze,retain))
         and len(freeze)+len(retain) and delta.is_floating_point()and delta.numel(),"Invalid response")
    if base is not None:
        need(base.shape==delta.shape and base.dtype==delta.dtype and base.device==delta.device and
             torch.isfinite(base).all(),"Unmatched parent storage")
    work=delta.device if delta.device.type!="mps"else "cpu"
    d=delta.to(device=work,dtype=torch.double)
    need(d.norm()>0,"No proposed direction")
    fields=torch.cat([freeze.to(d),retain.to(d)])
    # Match the response of the actual donor candidate on the storage grid.
    def applied(update):
        return update.to(d) if base is None else (base+update).to(d)-base.to(d)
    donor=applied(delta)
    need(torch.isfinite(donor).all(),"Nonfinite candidate on storage grid")
    wanted=fields@donor.T
    wanted[:len(freeze)]=0.
    u,s,v=torch.linalg.svd(fields,full_matrices=False)
    keep=s>s.max()*1e-8
    inverse=(v[keep].T/s[keep])@u[:,keep].T
    initial=donor if objective=="nearest"else torch.zeros_like(d)
    proposal=initial+(inverse@(wanted-fields@initial.T)).T
    best=None
    for _ in range(rounds):
        update=proposal.to(delta)
        actual=applied(update)
        if not torch.isfinite(actual).all():break
        residue=fields@actual.T-wanted
        error=float(residue.abs().max())
        if best is None or error<best[0]:best=(error,update,actual)
        if error<=tolerance:break
        proposal=proposal-(inverse@residue).T
    need(best is not None and best[0]<=tolerance,"Incompatible response constraints at storage precision")
    err,out,stored=best
    return out,dict(error=err,rank=int(keep.sum()),changed_fraction=float((stored-donor).norm()/d.norm()),
                    changed=int(stored.count_nonzero()),objective=objective,stored=base is not None)


__all__=["constrained"]
