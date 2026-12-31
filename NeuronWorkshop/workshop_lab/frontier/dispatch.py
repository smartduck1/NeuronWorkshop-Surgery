"""Explicit task contracts for mixed CPU batches. No task inferred from the prompt."""
from __future__ import annotations
import torch

def route_state(phase):
    if 'E' not in phase or 'always' in phase:
        raise ValueError('Choose a conditional or phase head')
    return {**phase, 'gate': torch.zeros_like(phase['gate']), 'cutoff': phase['gate'].new_tensor(-1.0)}

__all__ = ['route_state']
