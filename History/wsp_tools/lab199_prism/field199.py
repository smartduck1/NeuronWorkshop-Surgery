"""A learned coordinate decoder for an entire frame. No image assets, raster rules or icon library in this module."""

import torch
from torch import nn
from torch.nn import functional as F


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "frequencies", torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * torch.pi
        )
        self.register_buffer("angles", torch.arange(1, 10).float())
        self.project = nn.Linear(8 * 12 + 8 + 18 + 10, 128)
        self.mid = nn.Sequential(
            nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128)
        )
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3)
        )

    def forward(self, xy, c):
        # Coordinate features and orientation vary continuously with a four-dimensional style code.
        u, v = xy.unbind(-1)
        dx = u - c[:, 6]
        dy = v - c[:, 7]
        r = (dx * dx + dy * dy + 0.00001).sqrt()
        phi = torch.atan2(dy, dx)
        a = dy + dx * c[:, 8] * 0.42
        ell = (dx * dx + 12 * a * a + 0.00001).sqrt()
        pts = torch.stack([u, v, dx, dy, r, ell, a, torch.log(r + 0.08)], 1)
        freq = (pts[:, :, None] * self.frequencies).flatten(1)
        direction = phi[:, None] * self.angles
        features = torch.cat(
            [pts, freq.sin(), freq.cos(), direction.sin(), direction.cos(), c], 1
        )
        z = self.project(features)
        return self.head(self.mid(z) + z).sigmoid()

    @torch.no_grad()
    def render(self, c, w=864, h=512):
        y, x = torch.meshgrid(
            torch.linspace(1, -1, h, device=c.device),
            torch.linspace(-w / h, w / h, w, device=c.device),
            indexing="ij",
        )
        pix = torch.stack([x, y], 2).view(-1, 2)
        rgb = torch.cat(
            [self(p, c.view(1, -1).expand(len(p), -1)) for p in pix.split(16384)]
        )
        return rgb.view(h, w, 3).permute(2, 0, 1).clamp(0, 1)
