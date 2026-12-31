"""Sample randomized pose parameters on a chosen PyTorch device."""
from __future__ import annotations
from workshop_lab.senses.links196 import frame
import torch
def random_pose(n,*,device='cpu'):
    return frame(torch.randn(n, 6, device=device))

__all__ = ['random_pose']
