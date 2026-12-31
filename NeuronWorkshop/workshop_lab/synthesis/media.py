"""Differentiable acoustic features matched to the independent SciPy teacher."""
from __future__ import annotations
from workshop_core.common import require
import torch
import numpy as np
import torch.nn.functional as F


def config(*,window=320,hop=80,bins=14,amplitude=.012,minimum=12,gain=300.):
    require(all(type(k)is int and k>0 for k in (window,hop,bins,minimum))
            and window%2==0 and hop<=window and 0<=amplitude<float("inf")and 0<gain<float("inf"),
            "Use an even window, valid hop, bins and positive gain")


def spectrogram(x,*,window=320,hop=80,bins=14,amplitude=.012,minimum=12,gain=300.):
    """Compute flattened time-by-frequency features from batched mono floating waveforms."""
    config(window=window,hop=hop,bins=bins,amplitude=amplitude,minimum=minimum,gain=gain)
    require(x.ndim==2 and x.numel()and torch.isfinite(x).all()and x.is_floating_point(),
            "Expected finite batch-by-time audio")
    x=x.to(torch.float32)if x.dtype!=torch.float64 else x
    w=torch.hann_window(window,device=x.device,dtype=x.dtype)
    length=max(window,x.shape[1]+(-x.shape[1]%hop))
    length+=-length%hop
    a=torch.stft(F.pad(x,(0,length-x.shape[1])),window,hop,window,w,center=True,
                 pad_mode='constant',return_complex=True).transpose(1,2)
    a=torch.log1p(a.abs()*(gain/(window/2)))
    rows=[]
    for row,t in zip(x,a,strict=True):
        ix=torch.where(row.abs()>amplitude)[0]
        require(len(ix)>=minimum,"No audible segment")
        edges=np.linspace(max(0,int(ix[0])//hop-1),min(len(t),int(ix[-1])//hop+2),bins+1)
        rows.append(torch.stack([t[int(i):max(int(i)+1,int(j))].mean(0)for i,j in zip(edges,edges[1:])]))
    return torch.stack(rows).flatten(1)


__all__=["config","spectrogram"]
