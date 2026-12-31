"""Learn which patches can transport appearance to a future site. No geometry labels or trajectory templates."""
from __future__ import annotations
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from workshop_lab.world.future197 import conv
from torch import nn
import torch
from .layout import Layout

class Transport(nn.Module):

    def __init__(self, *, width=2560,layout=Layout(),query_chunk=512):
        super().__init__()
        if type(query_chunk)is not int or query_chunk<1:raise ValueError('Invalid query block size')
        self.layout=layout
        self.query_chunk=query_chunk
        self.first = conv(4*layout.channels+layout.frames-2, 32, s=2)
        self.second = conv(32, 48, s=2)
        self.emit = nn.Sequential(nn.Conv2d(48+layout.maps,8, 1), nn.AvgPool2d(2), nn.Flatten())
        self.route = nn.Sequential(nn.Linear(8*layout.pooled+2*layout.bins, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, width))
        self.returned = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 8*layout.pixels))
        self.process = nn.Sequential(conv(56+layout.maps,64), conv(64, 64, 2), conv(64, 64, 3), conv(64, 64, 2), conv(64, 64))
        self.query = nn.Conv2d(64, layout.horizon*16, 1)
        self.key = nn.Conv2d(48, 16, 1)
        self.prompt = nn.Sequential(nn.Linear(2*layout.bins,64), nn.SiLU(), nn.Linear(64, 64))
        self.encode = nn.Sequential(conv(64, 48), nn.Conv2d(48, 32, 1), nn.PixelShuffle(2))
        self.finish = nn.Sequential(conv(40+layout.horizon*layout.channels,48), conv(48, 48), nn.Conv2d(48, 4*layout.horizon*(layout.channels+1), 3, padding=1), nn.PixelShuffle(2))

    def forward(self, block, v, latent, mode='full'):
        spec=self.layout
        x=spec.encode(v)
        if mode not in ("full","mute","audio","shuffle","no_transport"):raise ValueError("Invalid transport intervention")
        n=len(x)
        spec.validate_latent(latent,n,mode)
        anchor = x[:, ::2].median(1).values
        foreground = x[:, -1] - anchor
        features = torch.cat([anchor, x[:, -2], x[:, -1], foreground * 4, spec.differences(x)*5], 1)
        low = self.first(features)
        activity, audio = latent
        if mode == 'shuffle':
            activity = activity.roll(1, 0)
            audio = audio.roll(1, 0)
        if mode == 'audio':
            audio = audio.roll(1, 0)
        base = self.second(low)
        mid = torch.cat([base, activity], 1)
        q = self.route(torch.cat([self.emit(mid), audio], 1))
        imagine = self.returned(Inner.cross(block, q)).view(n,8,*spec.grid)
        if mode == 'mute':
            imagine = torch.zeros_like(imagine)
        ctx = self.process(torch.cat([mid, imagine], 1))
        ctx = ctx * (1 + self.prompt(audio).tanh()[:, :, None, None])
        queries = self.query(ctx).view(n,spec.horizon,16,spec.pixels).transpose(2, 3)
        keys = self.key(base).flatten(2)
        value = F.avg_pool2d(foreground, 4).flatten(2).transpose(1, 2)
        parts=[(q@keys[:,None]*.25).softmax(-1)@value[:,None]for q in queries.split(self.query_chunk,dim=2)]
        moved=torch.cat(parts,dim=2).transpose(2,3).reshape(n,spec.horizon*spec.channels,*spec.grid)
        if mode == 'no_transport':
            moved = moved * 0
        detail = self.finish(torch.cat([self.encode(ctx), low, F.interpolate(moved, scale_factor=2, mode='bilinear') * 4], 1)).view(n,spec.horizon,spec.channels+1,*spec.size)
        blend = detail[:,:,spec.channels:].sigmoid()
        correction = detail[:,:,:spec.channels] * 0.2 + F.interpolate(moved, scale_factor=4, mode='bilinear').view(n,spec.horizon,spec.channels,*spec.size)
        native=v.float()/255.
        baseline=native[:,::2].median(1).values
        blend=spec.resize(blend,v.shape[2:4]).permute(0,1,3,4,2)
        delta=spec.resize(correction,v.shape[2:4]).permute(0,1,3,4,2)
        return (baseline[:,None]+blend*(native[:,-1:]-baseline[:,None])+delta).clamp(0,1)

__all__ = ['Transport']
