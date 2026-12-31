"""A continuous early acoustic route. No transcript is used in the motion path."""
from __future__ import annotations
from workshop_core.common import require as need
import numpy as np
import torch
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from torch import nn
from scipy.signal import resample_poly
from scipy.io import wavfile

def mono(source,*,rate_out=16000):
    need(type(rate_out)is int and rate_out>0,'Expected a positive output sample rate')
    rate, s = wavfile.read(source)
    need(rate > 0 and s.ndim in [1, 2] and (s.dtype.kind in 'iuf'), 'expected PCM or float waveform')
    scale = float(-np.iinfo(s.dtype).min) if s.dtype.kind == 'i' else 1.0
    x = s.astype(np.float32) / scale
    if s.dtype.kind=='u':x=x/(1<<(s.dtype.itemsize*8-1))-1
    if x.ndim == 2:
        x = x.mean(1)
    need(len(x) > 10 and np.isfinite(x).all(), 'invalid recording')
    if rate != rate_out:
        x = resample_poly(x, rate_out, rate)
    return x

def spectrogram(wave,mel,*,hop=160):
    """Use a caller-supplied frequency filter bank. Its columns determine the FFT size."""
    need(mel.ndim==2 and min(mel.shape)>0 and mel.shape[1]>=2 and torch.isfinite(mel).all()
         and wave.ndim==2 and wave.numel()and torch.isfinite(wave).all(),"Bad wave or filter matrix")
    fft=2*(mel.shape[1]-1)
    need(type(hop)is int and 0<hop<=fft,"Invalid hop length")
    w=torch.hann_window(fft,device=wave.device)
    audio=wave.float()
    if audio.shape[1]<hop:audio=F.pad(audio,(0,hop-audio.shape[1]))
    st=torch.stft(audio,fft,hop,window=w,pad_mode="reflect" if audio.shape[1]>fft//2 else "constant",return_complex=True)
    x=(mel.to(audio)@st[:,:,:-1].abs().square()).clamp_min(1e-10).log10()
    return (torch.maximum(x,x.amax((1,2),keepdim=True)-8.)+4.)*.25

@torch.no_grad()
def acoustic(encoder,mel,wave,*,layers=None,forward=None,hop=160):
    """Summarize chosen acoustic stages. A custom forward(encoder, features) yields B,T,C tensors."""
    z=spectrogram(wave,mel,hop=hop)
    if forward is None:
        h=F.gelu(encoder.conv2(F.gelu(encoder.conv1(z.to(encoder.conv1.weight))))).transpose(1,2)
        need(h.shape[1]<=len(encoder.embed_positions.weight),"Audio window exceeds positional table")
        h=h+encoder.embed_positions.weight[None,:h.shape[1]]
        def states():
            x=h
            for layer in encoder.layers:
                x=layer(x,None)
                if isinstance(x,(tuple,list)):x=x[0]
                yield x
        values=states()
        if layers is None:layers=list(range(1,min(4,len(encoder.layers))))or[0]
    else:values=forward(encoder,z)
    if layers is not None:
        layers=list(layers)
        need(layers and all(type(i)is int and i>=0 for i in layers)and sorted(set(layers))==layers,
             "Choose increasing, distinct layer indices")
    out=[]
    for i,state in enumerate(values):
        if layers is None or i in layers:
            need(isinstance(state,torch.Tensor)and state.ndim==3 and len(state)==len(wave)
                 and state.numel()and torch.isfinite(state).all(),"Bad acoustic state")
            t=F.layer_norm(state.float(),(state.shape[-1],))
            out.extend([t.mean(1),t.std(1,unbiased=t.shape[1]>1)])
        if layers is not None and i==layers[-1]:break
    need(out and (layers is None or len(out)==2*len(layers)),"Unavailable encoder layer")
    return torch.cat(out,-1)

def window(x,*,length=20480,offset=1600):
    """Place the signal in a fixed input window with explicit leading silence."""
    x=np.asarray(x)
    need(x.ndim==1 and np.isfinite(x).all()and type(length)is int and type(offset)is int
         and 0<=offset<length,"Invalid waveform or window position")
    y=np.zeros(length,"float32")
    n=min(len(x),length-offset)
    y[offset:offset+n]=x[:n]
    return y

class Hearing(nn.Module):

    def __init__(self, *, width=2560, input_width=2304, labels=28):
        super().__init__()
        self.register_buffer('mu', torch.zeros(input_width))
        self.register_buffer('scale', torch.ones(input_width))
        self.lift = nn.Sequential(nn.Linear(input_width, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.17), nn.Linear(192, width))
        self.read = nn.Linear(width, labels)
        self.motor = nn.Linear(width, 3)

    def forward(self, shared, x):
        h = self.lift(((x - self.mu) / self.scale).clamp(-6, 6))
        inside = Inner.cross(shared, h)
        return (self.read(inside), self.motor(inside))

__all__ = ['mono', 'spectrogram', 'acoustic', 'window', 'Hearing']
