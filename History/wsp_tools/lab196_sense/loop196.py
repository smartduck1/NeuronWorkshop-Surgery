"""Recurrent view consistency and internal sound synthesis."""

from surface196 import *


def look(block, images, atlas, mode="live"):
    # Four views of the same pixels. Undo the camera roll on each prediction.
    x = F.interpolate(images, size=(64, 64), mode="area")
    c = x.new_tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    undo = torch.stack([torch.linalg.matrix_power(c, k) for k in range(4)])
    batch = torch.cat([torch.rot90(x, k, (2, 3)) for k in range(4)])
    candidates = block.retinal(block.mlp, batch).view(4, len(x), 3, 3)
    candidates = (undo[:, None] @ candidates).transpose(0, 1).contiguous()
    # Compare each pose under each surface identity. No requested angles or colors are passed.
    n = len(x)
    recon = paint(
        candidates[:, :, None].expand(n, 4, 3, 3, 3).reshape(-1, 3, 3),
        atlas,
        torch.arange(3, device=x.device).repeat(4 * n),
        40,
    )
    recon = recon.reshape(n, 4, 3, 3, 40, 40)
    view = x.roll(1, 0) if mode == "mismatch" else x
    residual = (
        (recon - F.interpolate(view, size=40, mode="area")[:, None, None])
        .abs()
        .mean((3, 4, 5))
        .amin(-1)
    )
    belief = (-residual / 0.004).softmax(-1)
    if mode == "uniform":
        belief = torch.full_like(belief, 0.25)
    combined = torch.einsum("bk,bkij->bij", belief, candidates)
    after = frame(torch.cat([combined[:, :, 0], combined[:, :, 1]], 1))
    return candidates[:, 0], after, belief, residual


class Impact(nn.Module):
    # An audio decoder trained on a bank of synthetic resonant impacts, at 32kHz.
    def __init__(self):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, 2560))
        self.out = nn.Sequential(
            nn.Linear(2560, 64), nn.SiLU(), nn.Linear(64, 8192, bias=False)
        )

    def forward(self, block, state, motion, energy):
        h = self.enter(torch.cat([state.flatten(1), motion, energy[:, None]], 1))
        return self.out(Inner.cross(block, h))
