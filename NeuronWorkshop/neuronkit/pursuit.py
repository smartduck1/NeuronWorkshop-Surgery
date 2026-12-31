"""Paired temporal interventions for a visual prediction experiment.

Only frames one and two are observations. The two members of each pair
share the exact same second frame, with time reversed. They have different
first frames and require different futures. A reader of the current picture
alone cannot choose between them. Sample sizes count source pairs.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .object_store import require
from .stateflow import _tensor


@dataclass(frozen=True)
class Movies:
    past: torch.Tensor
    present: torch.Tensor
    future: torch.Tensor
    offset: torch.Tensor
    center: torch.Tensor
    size: torch.Tensor

    def location(self, edge):
        """Endpoint half-plane. -1 indicates a subject centered on a boundary."""
        require(type(edge) is int and edge > 0, "expected positive image width")
        return (self.center * 2 > edge).long().masked_fill(self.center * 2 == edge, -1)


@torch.no_grad()
def plates(
    photos,
    velocity,
    *,
    seed,
    edge=98,
    sizes=(13, 17, 21, 25),
    texture=0.01,
    gradient=0.06,
    color=0.38,
    max_bytes=1024**3,
):
    """Place a source crop on a textured plane. No cuts or per-frame jitter.

    Supply one nonzero integer (vertical, horizontal) offset per photograph.
    Positive offsets point down or right. A paired movie with the opposite
    offset is generated automatically. Odd or even crop sizes are permitted.
    The integer center uses the lower-right of the central pixels on an
    even crop. Endpoints always lie on opposite sides on each moving axis.
    This is a synthetic one-step test without collision or occlusion.
    """
    require(
        _tensor(photos, 4)
        and photos.device.type == "cpu"
        and photos.min() >= 0.0
        and photos.max() <= 1.0
        and isinstance(velocity, torch.Tensor)
        and velocity.dtype == torch.long
        and velocity.device.type == "cpu"
        and velocity.shape == (len(photos), 2)
        and type(seed) is int
        and 0 <= seed < 2**63
        and type(edge) is int
        and 8 <= edge <= 32768
        and type(sizes) in (tuple, list)
        and sizes
        and all(type(v) is int and 1 <= v <= edge // 2 for v in sizes)
        and all(type(v) in (int, float) and 0.0 <= v <= 1.0 for v in (texture, gradient, color))
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid plate stream",
    )
    n, c = photos.shape[:2]
    bound = (edge - 1) // 2 - (max(sizes) + 1) // 2
    require(
        velocity.min() >= -bound and velocity.max() <= bound and (velocity != 0).any(1).all(),
        "outside frame or stationary subject",
    )
    need = 4 * (n * c * edge**2 * 22 + 3 * photos.numel() + n * 48)
    require(max_bytes >= need, "plate budget exceeded")
    g = torch.Generator().manual_seed(seed)

    def symmetric(*shape):
        return 2 * torch.rand(*shape, generator=g) - 1

    size = torch.tensor(sizes)[torch.randint(len(sizes), (n,), generator=g)]
    grid = torch.linspace(-1, 1, edge)
    shade = symmetric(n, c, 2, 1, 1)
    surface = 0.5 + color * symmetric(n, c, 1, 1)
    ramp = shade[:, :, 0] * grid + shade[:, :, 1] * grid[:, None]
    background = (
        surface + gradient * ramp + texture * torch.randn(n, c, edge, edge, generator=g)
    ).clamp_(0, 1)
    position = torch.empty((n, 2), dtype=torch.long)
    films = background[:, None].repeat(1, 3, 1, 1, 1)
    for i, s in enumerate(size.tolist()):
        picture = F.interpolate(
            photos[i : i + 1].float(), size=s, mode="bicubic", align_corners=False, antialias=True
        ).clamp_(0.0, 1.0)[0]
        half = s // 2
        for d, k in enumerate(velocity[i].abs().tolist()):
            if k:
                a = max(half + k, edge // 2 + 1 - k)
                b = min(edge - s + half - k, (edge - 1) // 2 + k)
                require(a <= b, "insufficient room for a pair")
                radius = min(4, k // 4)
                a = max(a, edge // 2 - radius)
                b = min(b, edge // 2 + radius)
                pos = int(torch.randint(a, b + 1, (1,), generator=g))
            else:
                pos = int(torch.randint(half, (edge - 1) // 2 - half + 1, (1,), generator=g))
                if torch.rand((), generator=g) > 0.5:
                    pos = edge - 1 - pos
            position[i, d] = pos
        for j in range(3):
            y, x = (position[i] + (j - 1) * velocity[i] - half).tolist()
            films[i, j, :, y : y + s, x : x + s] = picture

    def paired(a, b):
        return torch.stack([a, b], 1).flatten(0, 1)

    different = paired(velocity, -velocity)
    past = paired(films[:, 0], films[:, 2])
    now = films[:, 1].repeat_interleave(2, 0)
    return Movies(
        past,
        now,
        paired(films[:, 2], films[:, 0]),
        different,
        position.repeat_interleave(2, 0) + different,
        size.repeat_interleave(2),
    )
