"""A second, temporal-only pathway. Input differences are generic, without a known object, trajectory, or gravity term."""
from __future__ import annotations
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from torch import nn
import torch
from .layout import Layout

class Temporal(nn.Module):

    def __init__(self, *, width=2560,layout=Layout()):
        super().__init__()
        self.layout=layout
        self.project = nn.Sequential(nn.Linear((layout.frames-1)*(2*layout.grid[0]+layout.grid[1]+2), 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.18), nn.Linear(192, width))
        self.hidden = nn.Sequential(nn.Linear(width, 128), nn.SiLU())
        self.align = nn.Linear(128, layout.bins)
        self.clock = nn.Linear(128, layout.bins)
        self.map = nn.Linear(128, layout.maps*layout.pixels)

    def forward(self, block, x):
        frames=self.layout.encode(x)
        diff=(frames[:,1:]-frames[:,:-1]).abs().mean(2)
        d = diff.square().mul(15.0).clamp(max=2.0)
        axis1 = F.avg_pool1d(d.mean(-1), 2)
        axis2 = F.avg_pool1d(d.mean(-2), 4)
        strength = torch.stack([d.mean((-2, -1)), d.amax((-2, -1))], -1)
        feature = torch.cat([axis1, axis2, strength], -1)
        feature = F.pad(feature, (0, 0, 0, self.layout.frames-1-feature.size(1))).flatten(1)
        state = self.hidden(Inner.cross(block, self.project(F.normalize(feature, dim=1) * 24)))
        return (self.align(state), self.clock(state), self.map(state).view(-1,self.layout.maps,self.layout.pixels))

def revise(first, later):
    mag, map0, envelope = first
    timings, clock, mapdelta = later
    energy = envelope.mean(-1, keepdim=True) + timings - timings.mean(-1, keepdim=True)
    change = energy - envelope
    shifted = mag + F.interpolate(change[:, None], size=mag.shape[-1], mode='linear', align_corners=False)
    return (shifted, map0 + 0.7 * mapdelta, energy, clock)

__all__ = ['Temporal', 'revise']
