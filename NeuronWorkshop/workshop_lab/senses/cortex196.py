"""Exchange internal signals and compose coupled sensory modules at a chosen hidden width."""
from __future__ import annotations
import torch.nn.functional as F
from torch import nn
import torch
class Exchange(nn.Module):

    def __init__(self, *, width=2560,payload_width=46):
        super().__init__()
        self.question = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48))
        self.join = nn.Sequential(nn.Linear(payload_width+48, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, width))

    def forward(self, hidden, payload):
        q = self.question(F.normalize(hidden[:, -1].float()) * 32)
        residual = self.join(torch.cat([payload, q], 1))
        return torch.cat([hidden[:, :-1], hidden[:, -1:] + 0.18 * residual.to(hidden)[:, None]], 1)

def compose(present, future, heard):
    return torch.cat([present.flatten(1) * 4, future.flatten(1) * 4, heard], 1)

__all__ = ['Exchange', 'compose']
