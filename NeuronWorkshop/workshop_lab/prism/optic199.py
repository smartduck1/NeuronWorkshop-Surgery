"""Latent-space spatial binding. Accepts a configurable number of channels and spatial dimensions."""
from __future__ import annotations
import torch
from torch import nn

class Optic(nn.Module):

    def __init__(self,*,channels=4,features=8):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(channels, 24, 3, padding=1, stride=2), nn.SiLU(), nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 40, 3, padding=1, stride=2), nn.SiLU(), nn.Conv2d(40, 40, 3, padding=1), nn.SiLU())
        self.key = nn.Conv2d(40, 5, 1)
        self.value = nn.Conv2d(40, features, 1)
        y, x = torch.meshgrid((torch.arange(12) + 0.5) / 6 - 1, (torch.arange(16) + 0.5) / 8 - 1, indexing='ij')
        self.register_buffer('space', torch.stack([-x, -(x * x + y * y), x, -y, y])[None])
        self.scale = nn.Parameter(torch.ones(5) * 10.0)

    def forward(self, x):
        h = self.local(x)
        rows,cols=h.shape[-2:]
        space=self.space
        if space.shape[-2:]!=(rows,cols):
            y,u=torch.meshgrid((torch.arange(rows,device=h.device,dtype=h.dtype)+.5)*2/rows-1,
                              (torch.arange(cols,device=h.device,dtype=h.dtype)+.5)*2/cols-1,indexing="ij")
            space=torch.stack([-u,-(u*u+y*y),u,-y,y])[None]
        scores = self.key(h) + space * self.scale[None, :, None, None]
        a = scores.flatten(2).softmax(-1)
        return (a @ self.value(h).flatten(2).transpose(1, 2), a)

__all__ = ['Optic']
