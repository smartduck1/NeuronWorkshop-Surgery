"""A counterbalanced temporal test where three successive places can differ.

For each subject draw 16 images once. Cross the starting location with
the choice to move on neither axis, either one, or both. No phase label,
motion vector, future image or class identity belongs in a model input.
The three views share pixels, texture, camera and static distractors.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .object_store import require
from .stateflow import _tensor
from .crossroads import ceilings


@dataclass(frozen=True)
class Grid:
    bank: torch.Tensor
    scene: torch.Tensor
    subject: torch.Tensor
    centers: torch.Tensor
    sizes: torch.Tensor
    offset: torch.Tensor
    corners: torch.Tensor
    partner: torch.Tensor
    alternate: torch.Tensor

    def frames(self, phase, indices=None):
        """Phase 0 and 1 are observations. Phase 2 is for evaluation only."""
        require(type(phase) is int and 0 <= phase <= 2, "invalid view")
        col = self.scene[:, phase]
        if indices is not None:
            require(
                isinstance(indices, torch.Tensor)
                and indices.ndim == 1
                and indices.numel()
                and indices.dtype == torch.long
                and indices.device.type == "cpu"
                and bool(((indices >= 0) & (indices < len(col))).all()),
                "invalid trial indices",
            )
            col = col[indices]
        return self.bank[col]

    @property
    def distinct(self):
        u, v, w = self.corners.T
        return (u != v) & (u != w) & (v != w)

    def ceiling(self, *, max_bytes=512 * 1024**2):
        """Empirical best possible corner accuracy for a future-only readout."""
        require(
            type(max_bytes) is int
            and max_bytes >= len(self.scene) * (self.bank[0].numel() * 16 + 4096),
            "ceiling workspace exceeded",
        )
        return ceilings(
            self.frames(0),
            self.frames(1),
            self.corners[:, 2],
            max_bytes=max_bytes // 2 + 2048 * len(self.scene),
        )


def design(
    photos,
    *,
    seed,
    edge=98,
    stride=14,
    sizes=(9, 11, 13),
    texture=0.025,
    gradient=0.12,
    color=0.38,
    max_bytes=512 * 1024**2,
):
    """Use unnormalized CPU input in [0,1]. Corners use 2*bottom+right.

    All 64 movies of one subject come from its private bank of 16 real
    renderings. partner flips the movement choices on both axes, preserving
    the first frame and reversing both future labels. alternate preserves
    the second frame and reflects the trajectory when possible. Its index
    can equal the original row for a stationary example. Centers are (y,x).
    Objects wider than stride can straddle a boundary. The label refers
    to the center, and tests should report this difficulty separately.
    """
    require(
        _tensor(photos, 4)
        and photos.device.type == "cpu"
        and bool(photos.min() >= 0.0)
        and bool(photos.max() <= 1.0)
        and type(seed) is int
        and 0 <= seed < 2**63
        and type(edge) is int
        and 8 <= edge <= 32768
        and edge % 2 == 0
        and type(stride) is int
        and stride >= 2
        and stride % 2 == 0
        and 3 * stride < edge
        and isinstance(sizes, (list, tuple))
        and sizes
        and all(type(v) is int and 0 < v <= edge - 3 * stride for v in sizes)
        and all(type(x) in (int, float) and 0.0 <= x <= 1.0 for x in (texture, gradient, color)),
        "unsupported sensor movies",
    )
    n, c = photos.shape[:2]
    require(
        type(max_bytes) is int
        and max_bytes >= 4 * (32 * n * c * edge**2 + 6 * photos.numel() + 4096 * n),
        "temporal grid exceeds workspace",
    )
    rng = torch.Generator().manual_seed(seed)

    def noise(*shape):
        return 2.0 * torch.rand(*shape, generator=rng) - 1.0

    line = torch.linspace(-1.0, 1.0, edge)
    ramp = noise(n, c, 2, 1, 1)
    base = (
        0.5
        + color * noise(n, c, 1, 1)
        + gradient * (ramp[:, :, 0] * line + ramp[:, :, 1] * line[:, None])
    )
    background = (base + texture * torch.randn(n, c, edge, edge, generator=rng)).clamp_(0.0, 1.0)
    size = torch.tensor(sizes)[torch.randint(len(sizes), (n,), generator=rng)]
    images = background[:, None].repeat(1, 16, 1, 1, 1)
    for i, width in enumerate(size.tolist()):
        obj = F.interpolate(
            photos[i : i + 1].float(),
            size=width,
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )[0].clamp_(0.0, 1.0)
        start = (edge - 3 * stride) // 2 - width // 2
        for j in range(16):
            y = start + j // 4 * stride
            x = start + j % 4 * stride
            images[i, j, :, y : y + width, x : x + width] = obj
    # Build 4 x 4 complete starting points and four movement assignments.
    a = torch.arange(64 * n)
    subject = a // 64
    start = a % 16
    code = a % 64 // 16
    move = torch.stack((code // 2, code % 2), -1)
    first = torch.stack((start // 4, start % 4), -1)
    step = (1 - 2 * (first // 2)) * move
    index = first[:, None] + step[:, None] * torch.arange(3)[None, :, None]
    center = (edge - 3 * stride) // 2 + index * stride
    scene = (subject * 16)[:, None] + index[..., 0] * 4 + index[..., 1]
    bits = index // 2
    label = 2 * bits[..., 0] + bits[..., 1]
    alternate = subject * 64 + code * 16 + index[:, 2, 0] * 4 + index[:, 2, 1]
    return Grid(
        images.flatten(0, 1),
        scene,
        subject,
        center,
        size[subject],
        step * stride,
        label,
        a ^ 48,
        alternate,
    )
