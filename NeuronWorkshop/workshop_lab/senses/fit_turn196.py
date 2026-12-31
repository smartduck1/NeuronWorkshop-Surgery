"""Supervised dynamics using analytical rotations only as the training teacher and evaluation reference."""
from __future__ import annotations
import torch
import torch.nn.functional as F
def angles(p, q):
    rel = p @ q.transpose(-1, -2)
    diff = rel - rel.transpose(-1, -2)
    return torch.rad2deg(torch.atan2(diff.norm(dim=(-2, -1)) / 2 ** 0.5, rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1))

def commands(n,*,device='cpu'):
    axis = F.normalize(torch.randn(n, 3, device=device), dim=-1)
    axis[:n // 2] = F.one_hot(torch.randint(3, (n // 2,), device=device), 3).float()
    return axis * torch.empty(n, 1, device=device).uniform_(-1, 1)

__all__ = ['angles', 'commands']
