"""Dory state pairs to TAESD latents. This inference module has no drawing primitives or teacher images."""

from base193 import *
import torch
from torch import nn
import numpy as np
from safetensors.torch import load_file, save_file
from PIL import Image


def conv(a, b, s=1, bias=True):
    return nn.Conv2d(a, b, 3, stride=s, padding=1, bias=bias)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            conv(64, 64), nn.ReLU(), conv(64, 64), nn.ReLU(), conv(64, 64)
        )

    def forward(self, x):
        return (x + self.conv(x)).relu()


class Clamp(nn.Module):
    def forward(self, x):
        return (x / 3).tanh() * 3


def encoder():
    seq = [conv(3, 64), Residual()]
    for _ in range(3):
        seq.extend([conv(64, 64, 2, False), Residual(), Residual(), Residual()])
    return nn.Sequential(*seq, conv(64, 4))


def decoder():
    seq = [Clamp(), conv(4, 64), nn.ReLU()]
    for _ in range(3):
        seq.extend(
            [
                Residual(),
                Residual(),
                Residual(),
                nn.Upsample(scale_factor=2),
                conv(64, 64, 1, False),
            ]
        )
    return nn.Sequential(*seq, Residual(), conv(64, 3))


def load_decoder(w):
    net = decoder()
    net.load_state_dict({k[4:]: v for k, v in w.items() if k.startswith("dec.")})
    return net.to(w["S"].device).requires_grad_(False).eval()


def basis(u, v, mix):
    plain = torch.cat((u, v), dim=-1)
    if not mix:
        return plain
    return torch.cat((u, (u[:, :, None] * v[:, None, :]).flatten(1)), 1)


def latents(w, h_shape, h_color, mix=True):
    U = h_shape.float() @ w["S"]
    V = h_color.float() @ w["C"]
    return (basis(U, V, mix) @ w["blend" if mix else "plain"]).reshape(-1, 4, 16, 16)


def render(w, h_shape, h_color, net=None, mix=True):
    if net is None:
        net = load_decoder(w)
    z = latents(w, h_shape, h_color, mix)
    y = torch.cat([net(a) for a in z.split(6)]).clamp(0, 1)
    need(torch.isfinite(y).all(), "nonfinite pixels")
    return y


def pixels(y):
    return Image.fromarray(
        (y.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    )


def save_image(y, file):
    with Path(file).open("xb") as f:
        pixels(y).save(f, format="PNG")
