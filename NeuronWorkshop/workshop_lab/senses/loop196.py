"""Recurrent view consistency and internal sound synthesis."""
from __future__ import annotations
from workshop_lab.mind.inner195 import Inner
from torch import nn
import torch
class Impact(nn.Module):

    def __init__(self, *, width=2560,samples=8192):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, width))
        self.out = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, samples, bias=False))

    def forward(self, block, state, motion, energy):
        h = self.enter(torch.cat([state.flatten(1), motion, energy[:, None]], 1))
        return self.out(Inner.cross(block, h))

__all__ = ['Impact']
