"""Fit a regularized temporal readout and score event order using labeled examples."""
from __future__ import annotations
import torch
def ridge(x, y, lamb):
    from workshop_lab.frontier.scale import solve
    return solve(x,y,lamb).T.contiguous()

def classify(clock, q, y):
    pred = clock.timeline(q).argmax(1)
    return dict(pred=pred.tolist(), truth=y.tolist(), correct=int((pred == y).sum()), n=len(y))

__all__ = ['ridge', 'classify']
