"""Normalize classification responses and calculate margins for the internal vision experiments."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

def margins(image,*,threshold=255*.49,pixels=120):
    if image.ndim!=3 or not image.size or not np.isfinite(image).all()or type(pixels)is not int or pixels<1 or not np.isfinite(threshold):raise ValueError('Invalid HWC image or mask settings')
    mask = image.max(2) > threshold
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    active = np.bincount(lab.ravel()) >= pixels
    active[0] = False
    y, x = np.nonzero(active[lab])
    if len(x) == 0:
        return None
    h, w = mask.shape
    return [int(x.min()), int(w - 1 - x.max()), int(y.min()), int(h - 1 - y.max())]

def normalize(s):
    return s.strip().casefold()

__all__ = ['margins', 'normalize']
