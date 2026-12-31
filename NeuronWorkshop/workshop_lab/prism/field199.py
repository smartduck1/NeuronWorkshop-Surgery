"""A learned coordinate decoder for an entire frame. No image assets, raster rules or icon library in this module."""
from __future__ import annotations
import torch
from torch import nn

class Field(nn.Module):

    def __init__(self,*,conditions=10,channels=3):
        super().__init__()
        if type(conditions)is not int or conditions<9 or type(channels)is not int or channels<=0:
            raise ValueError("Use at least nine conditioning coordinates and positive channels")
        self.conditions=conditions
        self.channels=channels
        self.register_buffer('frequencies', torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * torch.pi)
        self.register_buffer('angles', torch.arange(1, 10).float())
        self.project = nn.Linear(8*12+8+18+conditions, 128)
        self.mid = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96,channels))

    def forward(self, xy, c):
        u, v = xy.unbind(-1)
        dx = u - c[:, 6]
        dy = v - c[:, 7]
        r = (dx * dx + dy * dy + 1e-05).sqrt()
        phi = torch.atan2(dy, torch.where((dx==0)&(dy==0),torch.ones_like(dx),dx))
        a = dy + dx * c[:, 8] * 0.42
        ell = (dx * dx + 12 * a * a + 1e-05).sqrt()
        pts = torch.stack([u, v, dx, dy, r, ell, a, torch.log(r + 0.08)], 1)
        freq = (pts[:, :, None] * self.frequencies).flatten(1)
        direction = phi[:, None] * self.angles
        features = torch.cat([pts, freq.sin(), freq.cos(), direction.sin(), direction.cos(), c], 1)
        z = self.project(features)
        return self.head(self.mid(z) + z).sigmoid()

    @torch.no_grad()
    def render(self, c, w=864, h=512):
        if c.numel()!=self.conditions or min(w,h)<1:raise ValueError('Invalid field coordinates')
        c=c.to(self.frequencies)
        y, x = torch.meshgrid(torch.linspace(1, -1, h, device=c.device), torch.linspace(-w / h, w / h, w, device=c.device), indexing='ij')
        pix = torch.stack([x, y], 2).view(-1, 2)
        pix=pix.to(c)
        rgb = torch.cat([self(p, c.view(1, -1).expand(len(p), -1)) for p in pix.split(16384)])
        return rgb.view(h,w,self.channels).permute(2, 0, 1).clamp(0, 1)

__all__ = ['Field']
