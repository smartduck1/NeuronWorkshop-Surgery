"""Counterbalanced movies and exact single-observation prediction ceilings.

Each subject occurs at four starting positions and can reach all four
endpoints in equal numbers of trials. The middle observation is a shared
midpoint. At the exact center all four futures are equiprobable. The outer
stationary scenes provide controls for hallucinated activity. Ground truth
and position metadata belong only in evaluation code.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import torch
from torch.nn import functional as F
from .object_store import require
from .stateflow import _tensor
from .pursuit import Movies


@dataclass(frozen=True)
class Crossroads(Movies):
    subject: torch.Tensor
    mask: torch.Tensor
    origin: torch.Tensor
    destination: torch.Tensor
    station: torch.Tensor
    opposite: torch.Tensor
    alternative: torch.Tensor


@torch.no_grad()
def square(
    photos,
    *,
    seed,
    distance=14,
    edge=98,
    sizes=(13, 17, 21),
    texture=0.025,
    gradient=0.10,
    color=0.4,
    max_bytes=768 * 1024**2,
):
    """Produce 16 distinct paths per photograph on the same backdrop.

    Shapes are [16*N,channels,edge,edge]. mask uses bit one for horizontal
    movement and bit two for vertical. Static paths have mask zero.
    Coordinates are vertical then horizontal. All start and endpoint
    images fit wholly on their respective sides of the central axes.
    Opposite preserves the second observation and reverses velocity.
    Alternative preserves only the first observation, flipping both targets.
    """
    require(
        _tensor(photos, 4)
        and photos.device.type == "cpu"
        and photos.min() >= 0.0
        and photos.max() <= 1.0
        and type(seed) is int
        and 0 <= seed < 2**63
        and type(edge) is int
        and edge % 2 == 0
        and 8 <= edge <= 32768
        and type(distance) is int
        and 2 <= distance
        and 2 * distance < edge
        and type(sizes) in (tuple, list)
        and sizes
        and all(type(v) is int and 1 <= v <= 2 * min(distance, edge // 2 - distance) for v in sizes)
        and all(type(v) in (int, float) and 0 <= v <= 1.0 for v in (texture, gradient, color))
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid scene dimensions",
    )
    n, c = photos.shape[:2]
    require(
        max_bytes >= 4 * (72 * n * c * edge * edge + 4 * photos.numel() + n * 500),
        "motion block exceeds budget",
    )
    g = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.rand(*dims, generator=g) * 2.0 - 1.0

    u = torch.linspace(-1.0, 1.0, edge)
    r = rand(n, c, 2, 1, 1)
    base = 0.5 + color * rand(n, c, 1, 1) + gradient * (r[:, :, 0] * u + r[:, :, 1] * u[:, None])
    base = (base + texture * torch.randn(n, c, edge, edge, generator=g)).clamp_(0.0, 1.0)
    positions = base[:, None].repeat(1, 9, 1, 1, 1)
    size = torch.tensor(sizes)[torch.randint(len(sizes), (n,), generator=g)]
    offsets = torch.empty(n, 2, dtype=torch.long)
    for i, s in enumerate(size.tolist()):
        room = min(distance, edge // 2 - distance) - (s + 1) // 2
        offsets[i] = edge // 2 + torch.randint(-room, room + 1, (2,), generator=g)
        res = F.interpolate(
            photos[i : i + 1].float(), size=s, mode="bicubic", align_corners=False, antialias=True
        ).clamp_(0.0, 1.0)[0]
        for j in range(9):
            y = int(offsets[i, 0]) - s // 2 + (j // 3 - 1) * distance
            x = int(offsets[i, 1]) - s // 2 + (j % 3 - 1) * distance
            positions[i, j, :, y : y + s, x : x + s] = res
    a = torch.arange(16 * n)
    subject = a // 16
    mask = a % 16 // 4
    source = a % 4
    destination = source ^ mask
    corners = torch.tensor([0, 2, 6, 8])
    start = corners[source]
    target = corners[destination]
    middle = (start + target) // 2
    direction = torch.stack([target // 3 - start // 3, target % 3 - start % 3], 1) // 2 * distance
    center = offsets[subject] + torch.stack([target // 3 - 1, target % 3 - 1], 1) * distance
    return Crossroads(
        positions[subject, start],
        positions[subject, middle],
        positions[subject, target],
        direction,
        center,
        size[subject],
        subject,
        mask,
        source,
        destination,
        middle,
        a ^ mask,
        a ^ 12,
    )


def _keys(images):
    require(
        _tensor(images, 4)
        and images.device.type == "cpu"
        and images.dtype in (torch.float16, torch.float32, torch.float64),
        "expected finite CPU observations",
    )
    # Byte equality is stricter than perceptual equivalence. Normalize
    # signed zero before hashing. The denominator contains every row.
    return [sha256((v + 0.0).detach().contiguous().numpy().tobytes()).digest() for v in images]


def ambiguity(keys, labels):
    """Best possible in-sample hits for any deterministic function of keys.

    Independent of the trained predictor. This is an optimistic empirical
    bound, not generalization performance. Use the actual effective inputs
    to include collisions due to normalization or quantization.
    """
    require(
        type(keys) in (tuple, list)
        and keys
        and isinstance(labels, torch.Tensor)
        and labels.dtype == torch.long
        and labels.shape == (len(keys),)
        and labels.device.type == "cpu"
        and labels.min() >= 0,
        "invalid conditioned labels",
    )
    groups = {}
    for a, b in zip(keys, labels.tolist(), strict=True):
        v = groups.setdefault(a, {})
        v[b] = v.get(b, 0) + 1
    return dict(
        n=len(keys),
        groups=len(groups),
        tied=sum(len(v) > 1 for v in groups.values()),
        maximum=sum(max(v.values()) for v in groups.values()),
        ambiguous=sum(sum(v.values()) for v in groups.values() if len(v) > 1),
    )


def ceilings(past, present, labels, *, max_bytes=512 * 1024**2):
    require(
        isinstance(past, torch.Tensor)
        and isinstance(present, torch.Tensor)
        and past.shape == present.shape
        and past.dtype == present.dtype
        and type(max_bytes) is int
        and max_bytes >= past.numel() * past.element_size() * 2 + 4096 * len(past),
        "inconsistent observations or budget",
    )
    a = _keys(past)
    b = _keys(present)
    return dict(
        first=ambiguity(a, labels),
        second=ambiguity(b, labels),
        both=ambiguity(list(zip(a, b)), labels),
    )
