"""Combine event context and prior observations in a recurrent future-prediction module."""
from __future__ import annotations
from workshop_lab.world.echo197 import revise
import torch
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from torch import nn
from .layout import Layout

def context(layer, core, temporal, x):
    if core.layout!=temporal.layout:raise ValueError('Mismatched observation layouts')
    first = core(layer, x)
    _, activity, level, clock = revise(first, temporal(layer, x))
    return ((activity - activity.mean(-1, keepdim=True)).reshape(len(x),core.layout.maps,*core.layout.grid), torch.cat([clock.log_softmax(1), level], 1))

def conv(a, b, d=1, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, d, dilation=d), nn.GroupNorm(4, b), nn.SiLU())

class Future(nn.Module):

    def __init__(self, *, width=2560,layout=Layout()):
        super().__init__()
        self.layout=layout
        self.early = conv(3*layout.channels+layout.frames-2, 24, s=2)
        self.local = conv(24, 32, s=2)
        self.cast = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(32+layout.maps, 8, 1), nn.SiLU(), nn.Flatten())
        self.path = nn.Sequential(nn.Linear(8*layout.pooled+2*layout.bins, 192), nn.SiLU(), nn.Linear(192, width))
        self.decode = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 4*layout.pixels))
        self.spatial = nn.Sequential(conv(36+layout.maps,48), conv(48, 48, 2), conv(48, 48, 4), conv(48, 32, 2), conv(32, 32))
        self.finish = nn.Sequential(conv(56, 32), conv(32, 32), nn.Conv2d(32, layout.channels*layout.horizon*4, 3, 1, 1), nn.PixelShuffle(2))
        with torch.no_grad():
            self.finish[-2].weight.mul_(0.01)
            self.finish[-2].bias.zero_()

    def forward(self, block, v, latent, mode='full'):
        spec=self.layout
        x=spec.encode(v)
        if mode not in ("full","mute","shuffle","audio"):raise ValueError("Invalid intervention")
        spec.validate_latent(latent,len(v),mode)
        features = torch.cat([x[:, 0], x[:, -2], x[:, -1], spec.differences(x)*4], 1)
        low = self.early(features)
        activity, audio = latent
        if mode == 'shuffle':
            activity = activity.roll(1, 0)
            audio = audio.roll(1, 0)
        if mode == 'audio':
            audio = audio.roll(1, 0)
        mid = torch.cat([self.local(low), activity], 1)
        q = self.path(torch.cat([self.cast(mid), audio], 1))
        imagine = self.decode(Inner.cross(block, q)).view(len(v),4,*spec.grid)
        if mode == 'mute':
            imagine = torch.zeros_like(imagine)
        y = self.spatial(torch.cat([mid, imagine], 1))
        y = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)
        delta = self.finish(torch.cat([low, y], 1)).view(len(v),spec.horizon,spec.channels,*spec.size)
        return (v[:,-1:].float()/255.+spec.resize(delta,v.shape[2:4]).permute(0,1,3,4,2)).clamp(0,1)

__all__ = ['context', 'Future']
