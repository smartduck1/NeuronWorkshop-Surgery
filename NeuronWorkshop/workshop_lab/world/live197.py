"""Predict future visual activity and place a label before seeing the future. No shape models or motion equations."""
from __future__ import annotations
from workshop_lab.mind.inner195 import Inner
from torch import nn
import torch
import numpy as np
import torch.nn.functional as F
class Motion(nn.Module):

    def __init__(self, *, width=2560):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(5, 24, 3, 2, 1), nn.SiLU(), nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 24, 3, 1, 1), nn.SiLU())
        self.write = nn.Sequential(nn.AvgPool2d(2), nn.Flatten(), nn.Linear(24 * 6 * 8, 128), nn.SiLU(), nn.Linear(128, width))
        self.back = nn.Linear(width, 6 * 12 * 16)
        self.local = nn.Sequential(nn.Conv2d(30, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 3, padding=1))

    def forward(self, block, x, mute=False):
        local = self.encode(x)
        ctx = self.back(Inner.cross(block, self.write(local))).view(-1, 6, 12, 16)
        return self.local(torch.cat([local, ctx * 0 if mute else ctx], 1)).flatten(1)

def small(x):
    return x.astype(np.float32).mean(-1).reshape(48, 5, 64, 5).mean((1, 3)) / 255.0

def change(first, last):
    d = np.abs(last - first)
    return d.reshape(12, 4, 16, 4).mean((1, 3)).flatten()

def inputs(seq):
    d = np.stack(seq)[::2]
    return np.concatenate([d[-1:] * 0.5, np.diff(d, axis=0) * 6])

def regions(mean):
    score = mean.reshape(12, 16).clone()
    picks = []
    for i in range(6):
        dims = F.avg_pool2d(score[None, None], (2, 3), stride=1)[0, 0]
        y, x = divmod(int(dims.argmax()), 14)
        picks.append([int((y + j) * 16 + x + k) for j in range(2) for k in range(3)])
        score[y:y + 2, x:x + 3] = -1.0
    return picks

__all__ = ['Motion', 'small', 'change', 'inputs', 'regions']
