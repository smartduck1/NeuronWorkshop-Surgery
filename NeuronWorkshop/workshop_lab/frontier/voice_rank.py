"""Factor caller-supplied two-layer speech or classifier weights in a calibrated activation basis."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from workshop_lab.frontier.voice import B1,B2,W1,W2,quantize


def candidate(w,u,center,rank,*,first=(W1,B1)):
    """Return a quantized low-rank first layer with a bias matching the original at center."""
    weight,bias=(w[k].detach().float()for k in first)
    if weight.ndim!=2 or bias.shape!=(len(weight),)or type(rank)is not int or not 0<rank<=len(weight):
        raise ValueError("Choose a rank between one and the hidden width")
    center=torch.as_tensor(center).to(weight)
    if center.shape!=(weight.shape[1],)or not all(torch.isfinite(t).all()for t in (weight,bias,center)):
        raise ValueError("Invalid center or parameters")
    if rank==len(weight):
        basis=torch.eye(rank,device=weight.device,dtype=weight.dtype)
    else:
        if u is None or u.ndim!=2 or u.shape[0]!=len(weight)or u.shape[1]<rank:
            raise ValueError("Supply a hidden-by-rank calibration basis")
        basis=u[:,:rank].to(weight).contiguous()
        if not torch.allclose(basis.T@basis,torch.eye(rank,device=weight.device),rtol=2e-4,atol=2e-4):
            raise ValueError("Choose orthonormal basis columns")
    code,s=quantize(basis.T@weight)
    low=code.float()*s[:,None]
    adjusted=bias+(weight-basis@low)@center
    if not torch.isfinite(adjusted).all():raise ValueError("Nonfinite correction")
    return dict(code=code,scale=s,basis=basis,bias=adjusted)


def materialize(params):
    """Return an ordinary dense layer suitable for a later capture_edit and native bake."""
    low=params["code"].float()*params["scale"][:,None]
    return params["basis"]@low,params["bias"].clone()


def predict(w,params,x,*,last=(W2,B2),activation=F.gelu):
    """Evaluate the low-rank path without expanding it into the original matrix."""
    low=params["code"].float()*params["scale"][:,None]
    h=F.linear(F.linear(x.to(low),low),params["basis"],params["bias"])
    return F.linear(activation(h),w[last[0]].to(h),w[last[1]].to(h))


__all__=['candidate','materialize','predict']
