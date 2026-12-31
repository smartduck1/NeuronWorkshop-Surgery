"""Build research image encoders, decoders and residual blocks and convert model outputs to pixels."""
from __future__ import annotations
import torch
from torch import nn
from PIL import Image

def conv(a, b, s=1, bias=True):
    return nn.Conv2d(a, b, 3, stride=s, padding=1, bias=bias)

class Residual(nn.Module):

    def __init__(self,width=64):
        super().__init__()
        self.conv = nn.Sequential(conv(width,width),nn.ReLU(),conv(width,width),nn.ReLU(),conv(width,width))

    def forward(self, x):
        return (x + self.conv(x)).relu()

class Clamp(nn.Module):

    def forward(self, x):
        return (x / 3).tanh() * 3

def _check(channels,width,latent,levels):
    if any(type(n)is not int or n<=0 for n in (channels,width,latent))or type(levels)is not int or levels<0:
        raise ValueError("Use positive channels, width and latent size and nonnegative levels")

def encoder(*,channels=3,width=64,latent=4,levels=3):
    """Build an untrained image encoder. Each level halves the spatial resolution."""
    _check(channels,width,latent,levels)
    seq=[conv(channels,width),Residual(width)]
    for _ in range(levels):
        seq.extend([conv(width,width,2,False),Residual(width),Residual(width),Residual(width)])
    return nn.Sequential(*seq,conv(width,latent))

def decoder(*,channels=3,width=64,latent=4,levels=3):
    """Build the corresponding decoder. Fit or load weights before evaluating quality."""
    _check(channels,width,latent,levels)
    seq=[Clamp(),conv(latent,width),nn.ReLU()]
    for _ in range(levels):
        seq.extend([Residual(width),Residual(width),Residual(width),nn.Upsample(scale_factor=2),conv(width,width,1,False)])
    return nn.Sequential(*seq,Residual(width),conv(width,channels))

def basis(u, v, mix):
    plain = torch.cat((u, v), dim=-1)
    if not mix:
        return plain
    return torch.cat((u, (u[:, :, None] * v[:, None, :]).flatten(1)), 1)

def pixels(y):
    if y.ndim!=3 or y.shape[0]not in (1,3,4)or not torch.isfinite(y).all():raise ValueError("Use a finite CHW image")
    a=(y.detach().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
    return Image.fromarray(a[...,0] if a.shape[-1]==1 else a)

__all__ = ['conv', 'Residual', 'Clamp', 'encoder', 'decoder', 'basis', 'pixels']
