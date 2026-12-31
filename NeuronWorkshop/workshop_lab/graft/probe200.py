"""Measure modality survival, layer separation and loss of left-right binding without test data."""
from __future__ import annotations
import torch
def decoder(h, y, reg):
    from workshop_lab.frontier.scale import solve
    return solve(h,y,reg).to(h)

__all__ = ['decoder']
