"""Latent-space spatial binding. Receives internal four-channel imagery only."""

from base199 import *
import torch
from torch import nn
import torch.nn.functional as F


class Optic(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 40, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(40, 40, 3, padding=1),
            nn.SiLU(),
        )
        self.key = nn.Conv2d(40, 5, 1)
        self.value = nn.Conv2d(40, 8, 1)
        y, x = torch.meshgrid(
            (torch.arange(12) + 0.5) / 6 - 1,
            (torch.arange(16) + 0.5) / 8 - 1,
            indexing="ij",
        )
        self.register_buffer(
            "space", torch.stack([-x, -(x * x + y * y), x, -y, y])[None]
        )
        self.scale = nn.Parameter(torch.ones(5) * 10.0)

    def forward(self, x):
        h = self.local(x)
        scores = self.key(h) + self.space * self.scale[None, :, None, None]
        a = scores.flatten(2).softmax(-1)
        return a @ self.value(h).flatten(2).transpose(1, 2), a
