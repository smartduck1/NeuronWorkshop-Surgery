"""Compare complete time-aligned waveform responses, including missing or added audio."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def distance(ref,y,*,window=1024,hop=256):
    """Return relative log spectral drift and signed sample-count change for mono or multichannel TD signals.

    Inputs have shape (..., time). Pad with silence to a common length.
    Reject a reference with no measurable content.
    """
    if (ref.ndim<1 or ref.shape[:-1]!=y.shape[:-1]or type(window)is not int or window<2 or
        type(hop)is not int or not 1<=hop<=window or not all(
            a.is_floating_point() and a.numel() and torch.isfinite(a).all()for a in (ref,y))):
        raise ValueError("Choose finite aligned channels and a valid STFT configuration")
    n=max(ref.shape[-1],y.shape[-1])
    def spec(x):
        x=x.float().to(ref.device).reshape(-1,x.shape[-1])
        x=F.pad(x,(0,n-x.shape[-1]))
        return torch.stft(x,window,hop,window=torch.hann_window(window,device=x.device),
                          pad_mode="constant",return_complex=True).abs().log1p()
    a,b=spec(ref),spec(y)
    top=a.norm()
    if not (top>0 and torch.isfinite(top) and torch.isfinite(b).all()):
        raise ValueError("Choose a meaningful reference and representable audio")
    return dict(spectral=float((a-b).norm()/top),frames=y.shape[-1]-ref.shape[-1])


__all__=['distance']
