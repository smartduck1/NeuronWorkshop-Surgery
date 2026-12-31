"""Construct synthetic damped audio impulses for motion experiments. This is a training fixture."""
from __future__ import annotations
import torch
def impulse(q,movement,e,*,samples=8192,rate=32000):
    if type(samples)is not int or samples<=0 or type(rate)is not int or rate<=10704:raise ValueError("Use a positive length and sufficient sample rate")
    t=torch.arange(samples,device=q.device,dtype=q.dtype)[None,:]/rate
    freq = q.new_tensor([220, 329.63, 440, 554.37, 659.26, 880, 1174.66, 1760, 2217, 3104, 4197, 5352])
    harmonics = torch.sin(2 * torch.pi * freq[:, None] * t) * torch.exp(-t * torch.linspace(16,90,12,device=q.device,dtype=q.dtype)[:, None])
    z = q[:, 2, :]
    bands = torch.cat([z, -z], 1).clamp_min(0).square()
    hi = torch.cat([movement, -movement], 1).clamp_min(0)
    signal = torch.cat([bands, hi * 0.65], 1) @ harmonics
    return signal * e[:, None] * (1 - torch.exp(-t * 1950))

__all__ = ['impulse']
