"""Compile the phase edit into a four-bit or eight-bit storage artifact."""
from __future__ import annotations
import torch

def quantize(t, bits):
    if bits not in (4, 8) or not t.isfinite().all() or t.numel() % 64:
        raise ValueError('Invalid quantizer input')
    x = t.float().reshape(-1, 64)
    peak = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(1) / peak).clamp_min(1e-12)
    codes = ((x / scale[:, None]).round().clamp(-peak, peak) + peak).to(torch.uint8)
    if bits == 4:
        codes = codes[:, ::2] | codes[:, 1::2] << 4
    return (codes.contiguous(), scale)

def restore(codes, scale):
    if codes.ndim != 2 or codes.size(1) not in (32, 64) or codes.dtype != torch.uint8 or (scale.shape != (len(codes),)):
        raise ValueError('Invalid code layout')
    four = codes.size(1) == 32
    if four:
        codes = torch.stack((codes & 15, codes >> 4), 2).flatten(1)
    return (codes.float() - (7 if four else 127)) * scale[:, None]

__all__ = ['quantize', 'restore']
