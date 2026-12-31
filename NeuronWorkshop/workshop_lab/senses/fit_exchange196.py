"""Estimate leading directions for linking sensory and hidden activation banks."""
from __future__ import annotations
def leading(pose):
    z = pose[:, 2, :]
    k = z.abs().argmax(-1)
    return 2 * k + (z.gather(1, k[:, None]).squeeze(1) < 0).long()

__all__ = ['leading']
