"""Independent reference transform for checking differentiable acoustic features."""
from __future__ import annotations
import numpy as np
from scipy.signal import stft


def features(wave,*,rate=8000,window=320,hop=80,bins=14,amplitude=.012,minimum=12,gain=300.):
    """Return time-by-frequency log magnitudes over the audible region of mono audio."""
    if not (all(type(q)is int and q>0 for q in (rate,window,hop,bins,minimum))and window%2==0
            and hop<=window and 0<=amplitude<float("inf")and 0<gain<float("inf")):
        raise ValueError("Invalid time-frequency settings")
    wave=np.asarray(wave)
    if wave.ndim!=1 or not wave.size or wave.dtype.kind!='f'or not np.isfinite(wave).all():
        raise ValueError("Expected finite normalized mono samples")
    ix=np.flatnonzero(np.abs(wave)>amplitude)
    if len(ix)<minimum:raise ValueError("Need audible samples")
    x=np.pad(wave,(0,max(0,window-len(wave))))
    _,_,z=stft(x,rate,nperseg=window,noverlap=window-hop,nfft=window)
    a=np.log1p(gain*np.abs(z.T))
    edges=np.linspace(max(0,ix[0]//hop-1),min(len(a),ix[-1]//hop+2),bins+1)
    return np.stack([a[int(i):max(int(i)+1,int(j))].mean(0)for i,j in zip(edges,edges[1:])])


__all__=['features']
