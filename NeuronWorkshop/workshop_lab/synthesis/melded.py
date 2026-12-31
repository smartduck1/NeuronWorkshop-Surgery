"""Route individual MLP positions back through a frozen reference for an ablation.

Use with quiet(extended, banks, original=before) while both modules are in
eval mode. Width and tensor names come from the reference and the supplied
gate projection. For custom architectures supply a gate callback and
original_width. The context restores the prior forward method on exit.
"""
from __future__ import annotations

from contextlib import contextmanager
import types
import torch
from workshop_core.common import as_int,require


@contextmanager
def quiet(mlp,banks,*,original,original_width=None,gate=None,threshold=0.):
    """Apply a temporary gate. Choose a separate, unmodified reference callable.

    For the default gate, split appended gate activations into equally sized
    banks. A position opens if a bank's average exceeds threshold. A custom
    gate(mlp, hidden_states) should return only the added drives.
    """
    from workshop_core.common import number
    banks=as_int(banks,"banks",1)
    limit=number(threshold,"threshold")
    require(callable(original)and original is not mlp,"Supply a separate frozen reference")
    require(not mlp.training and not getattr(original,"training",False),"Use evaluation mode for both modules")
    if gate is None:
        if original_width is None:
            original_width=getattr(getattr(original,"gate_proj",None),"out_features",None)
        cut=as_int(original_width,"original width",1)
        proj=mlp.gate_proj
        require(0<cut<proj.out_features and (proj.out_features-cut)%banks==0,"Select a valid appended bank layout")
        def gate(model,x):
            values=proj(x)[...,cut:]
            if hasattr(model,"suv_gate"):
                values=values*(model.suv_gate[cut:]*model.suv_scale)
            return values
    dense=mlp.forward
    previous=vars(mlp).get("forward")
    def guarded(self,hidden_states):
        require(not self.training and not getattr(original,"training",False),"Evaluation mode changed")
        drive=gate(self,hidden_states)
        require(drive.shape[:-1]==hidden_states.shape[:-1] and drive.shape[-1]>=banks
                and drive.shape[-1]%banks==0 and bool(torch.isfinite(drive).all()),"Bad gate observations")
        mask=drive.float().unflatten(-1,(banks,-1)).mean(-1).amax(-1,keepdim=True)>limit
        if bool(mask.all()):return dense(hidden_states)
        old=original(hidden_states)
        if not bool(mask.any()):return old
        new=dense(hidden_states)
        require(old.dtype==new.dtype and old.device==new.device and old.shape==new.shape
                and old.shape[:-1]==mask.shape[:-1],"Reference and extended shapes differ")
        return torch.where(mask,new,old)
    mlp.forward=types.MethodType(guarded,mlp)
    try:
        yield mlp
    finally:
        if previous is None:delattr(mlp,"forward")
        else:mlp.forward=previous


__all__=["quiet"]
