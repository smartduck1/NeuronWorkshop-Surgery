"""Process hidden states and visual evidence together in a configurable-width PyTorch module."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class Thought(nn.Module):

    def __init__(self, *, width=2560,visual_width=80):
        super().__init__()
        self.question = nn.Sequential(nn.Linear(width, 32), nn.LayerNorm(32))
        self.write = nn.Sequential(nn.Linear(visual_width+32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, width))

    def forward(self, hidden, visual):
        source = F.normalize(hidden[:, -1].float()) * 32
        change = self.write(torch.cat([self.question(source), visual], -1))
        update = hidden[:, -1] + change.to(hidden) * 0.2
        return torch.cat((hidden[:, :-1], update[:, None]), 1)

__all__ = ['Thought']
