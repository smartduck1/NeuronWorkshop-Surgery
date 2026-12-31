"""Visual-only prediction of future movement and impact spectra using the shared language weights."""
from __future__ import annotations
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from workshop_core.common import require as need
from torch import nn
import torch
from .layout import Layout

class Fall(nn.Module):

    def __init__(self, *, width=2560,layout=Layout()):
        super().__init__()
        self.layout=layout
        self.backbone = nn.Sequential(nn.Conv2d(2*layout.channels+layout.frames+1, 32, 5, 2, 2), nn.GroupNorm(4, 32), nn.SiLU(), nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(4, 48), nn.SiLU(), nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(4, 64), nn.SiLU())
        self.write = nn.Sequential(nn.AdaptiveAvgPool2d((5, 8)), nn.Flatten(), nn.Linear(64 * 5 * 8, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.13), nn.Linear(192, width))
        self.shared = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU())
        self.sound = nn.Linear(256, layout.spectrum[0]*layout.spectrum[1])
        self.motion = nn.Linear(256, layout.maps*layout.pixels)
        self.energy = nn.Linear(256, layout.bins)

    def forward(self, block, prefix):
        n, t, h, w, c = prefix.shape
        self.layout.check(prefix)
        x = prefix.float().permute(0, 1, 4, 2, 3) / 255.0
        d = x.mean(2)
        diff = (d[:, 1:] - d[:, :-1]) * 5
        seen = d.new_full((n, 1, h, w), t/self.layout.frames)
        v = torch.cat([x[:, 0], x[:, -1], d[:, -1:] - d[:, :1], F.pad(diff, (0, 0, 0, 0, 0, self.layout.frames-t)), seen], 1)
        features = self.backbone(v)
        latent = self.shared(Inner.cross(block, self.write(features)))
        return (self.sound(latent).reshape(n,*self.layout.spectrum), self.motion(latent).reshape(n,self.layout.maps,self.layout.pixels), self.energy(latent))

def to_wave(log_spectrum, seed=7041, iterations=24, *, window_size=256,hop=128,length=6400):
    """Reconstruct an approximate waveform from log magnitudes by iterative phase estimation."""
    need(log_spectrum.ndim==3 and log_spectrum.numel()and torch.isfinite(log_spectrum).all(),"Invalid magnitude grid")
    need(all(type(k)is int and k>0 for k in (iterations,window_size,hop,length)) and
         window_size%2==0 and hop<=window_size//2 and length>=window_size,"Invalid audio sampling layout")
    mag=log_spectrum.float().clamp(max=3.6888794541139363).exp().clamp(max=40.)
    mag = F.interpolate(mag[:, None], size=(window_size//2+1,length//hop+1), mode='bilinear', align_corners=False)[:, 0]
    gen = torch.Generator(device=mag.device).manual_seed(seed)
    unit = torch.polar(torch.ones_like(mag), torch.rand(mag.shape, device=mag.device, generator=gen) * 6.2831853)
    window = torch.hann_window(window_size, device=mag.device)
    for _ in range(iterations):
        signal = torch.istft(mag * unit, window_size, hop, window=window, length=length)
        z = torch.stft(signal, window_size, hop, window=window, return_complex=True)
        unit = z / z.abs().clamp_min(1e-06)
    return signal

__all__ = ['Fall', 'to_wave']
