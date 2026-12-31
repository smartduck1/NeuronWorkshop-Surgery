"""Learn a local update from prior observations and two imagined futures. No true future is visible during inference."""
from __future__ import annotations
import torch.nn.functional as F
from torch import nn
import torch
from .layout import Layout

class Revision(nn.Module):

    def __init__(self,*,layout=Layout(),planes=None):
        super().__init__()
        self.layout=layout
        self.planes=list(planes if planes is not None else (
            [0,1,3]if layout.maps==6 and layout.horizon==3
            else [j*layout.maps//layout.horizon for j in range(layout.horizon)]))
        if len(self.planes)!=layout.horizon or any(type(k)is not int or not 0<=k<layout.maps for k in self.planes):
            raise ValueError("Choose one activity plane per output time")
        self.time = nn.Sequential(nn.Linear(layout.bins*2,32), nn.SiLU(), nn.Linear(32, 8))
        self.compare = nn.Sequential(nn.Conv2d(6*layout.channels+10+layout.horizon,24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=3, dilation=3), nn.SiLU(), nn.Conv2d(24, 3, 1))

    def forward(self, v, first, second, latent):
        self.layout.check(v)
        self.layout.validate_latent(latent,len(v),"full")
        if first.shape!=(len(v),self.layout.horizon,*v.shape[2:])or first.shape!=second.shape:
            raise ValueError("Prediction dimensions changed")
        x = v.float() / 255.0
        last = x[:, -1:].expand_as(first)
        change = last - x[:, -2:-1]
        a, b = (first - last, second - last)
        active, clock = latent
        features = torch.cat([last, change * 8, a * 6, b * 6, (b - a).abs() * 8, (last - x[:, :1]).abs() * 5, change.abs().mean(-1, keepdim=True) * 10], -1)
        n, t, h, w, _ = features.shape
        phase = self.time(clock)[:, None, :, None, None].expand(n, t, -1, h, w)
        p = F.interpolate(active[:, self.planes], (h, w), mode='bilinear')[:, :, None]
        mark = torch.eye(t, device=x.device)[None, :, :, None, None].expand(n, -1, -1, h, w)
        inputs = torch.cat([features.permute(0, 1, 4, 2, 3), phase, p, mark], 2)
        coef = self.compare(inputs.flatten(0, 1)).softmax(1).permute(0, 2, 3, 1).view(n, t, h, w, 3)
        return ((last + coef[..., 1:2] * a + coef[..., 2:] * b).clamp(0, 1), coef)

__all__ = ['Revision']
