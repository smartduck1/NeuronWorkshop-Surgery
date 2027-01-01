"""The cube is a geometric scaffold. Orientation comes from the network. An implicit neural field supplies the surface colors."""

from links196 import *

FINISH = ["enamel", "contour", "signal"]
FACE = ["coral", "blue", "gold", "violet", "mint", "pink"]


class Material(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.pi * torch.tensor([1, 2, 3, 5, 9, 16]))
        self.ink = nn.Sequential(
            nn.Linear(38, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, uv, face, style):
        radius = uv.norm(dim=-1, keepdim=True)
        xy = torch.cat(
            [uv, radius, uv.abs().amax(-1, keepdim=True), uv.prod(-1, keepdim=True)], -1
        )
        phase = (uv[..., None] * self.freq).flatten(-2)
        h = torch.cat(
            [
                xy,
                phase.cos(),
                phase.sin(),
                F.one_hot(face, 6).float(),
                F.one_hot(style, 3).float(),
            ],
            -1,
        )
        return self.ink(h).sigmoid()

    @torch.no_grad()
    def atlas(self, side=256):
        a = torch.linspace(-1, 1, side, device=self.freq.device)
        v, u = torch.meshgrid(a, a, indexing="ij")
        uv = torch.stack([u, v], -1).reshape(-1, 2)
        parts = []
        for k in range(18):
            colors = []
            for block in uv.split(32768):
                ix = torch.full((len(block),), k % 6, device=a.device, dtype=torch.long)
                colors.append(self(block, ix, torch.full_like(ix, k // 6)))
            parts.append(torch.cat(colors).view(side, side, 3))
        return torch.stack(parts)


def camera(size, device):
    line = (torch.arange(size, device=device) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(line, line, indexing="ij")
    return torch.stack([0.331 * x, -0.331 * y, -torch.ones_like(x)], -1).view(-1, 3)


def paint(
    pose, atlas, style, side=64, extent=None, background=None, light=None, labels=False
):
    # Explicit pinhole projection with ray-slab intersection. All textures originate at the learned field.
    n = len(pose)
    dev = pose.device
    rays = camera(side, dev)
    d = rays[None] @ pose
    origin = 6.1 * pose[:, 2:3]
    if extent is None:
        extent = pose.new_ones(n, 3)
    half = extent[:, None]
    rec = torch.where(d.abs() > 1.0e-7, d, 1.0e-7).reciprocal()
    t0 = (-half - origin) * rec
    t1 = (half - origin) * rec
    entry, axis = torch.minimum(t0, t1).max(-1)
    exit_ = torch.maximum(t0, t1).amin(-1)
    keep = (entry < exit_) & (entry > 0)
    local = ((origin + d * entry[..., None]) / half).clamp(-1, 1)
    scale = torch.gather(local, -1, axis[..., None]).squeeze(-1).sign()
    face = 2 * axis + (scale < 0).long()
    index = torch.arange(n, device=dev)[:, None]
    xyz = pose.transpose(-1, -2)[index, axis] * scale[..., None]
    u = torch.gather(local, -1, ((axis + 1) % 3)[..., None]).squeeze(-1) * scale
    v = torch.gather(local, -1, ((axis + 2) % 3)[..., None]).squeeze(-1)
    uv = torch.stack([u, v], -1)
    pix = ((uv + 1) * 0.5 * (atlas.size(1) - 1)).round().long()
    material = atlas[face + 6 * style[:, None], pix[..., 1], pix[..., 0]]
    if light is None:
        light = pose.new_tensor([-0.42, 0.66, 0.55])[None].expand(n, 3)
    strength = (xyz * F.normalize(light, dim=-1)[:, None]).sum(-1, keepdim=True)
    lit = (0.75 + strength * 0.27).clamp(0.48, 1.1)
    rim = uv.abs().amax(-1, keepdim=True)
    # Small specular highlight at the silhouette.
    rgb = material * lit * (
        1 - 0.19 * ((rim - 0.968) / 0.032).clamp(0, 1)
    ) + 0.1 * strength.clamp(0, 1).pow(10)
    if background is None:
        background = pose.new_tensor([[0.048, 0.075, 0.126]]).expand(n, 3)
    vignette = (1.28 - rays[None, :, :2].square().sum(-1, keepdim=True) * 3).clamp_min(
        0.25
    )
    rgb = torch.where(keep[..., None], rgb, background[:, None] * vignette)
    result = rgb.reshape(n, side, side, 3).permute(0, 3, 1, 2).clamp(0, 1)
    if labels:
        return result, torch.where(keep, face, -1).view(n, side, side)
    return result
