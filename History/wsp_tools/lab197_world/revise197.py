"""Learn a local update from prior observations and two imagined futures. No true future is visible during inference."""

from transfer197 import *


class Revision(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, 8))
        self.compare = nn.Sequential(
            nn.Conv2d(31, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )

    def forward(self, v, first, second, latent):
        x = v.float() / 255.0
        last = x[:, -1:].expand_as(first)
        change = last - x[:, -2:-1]
        a, b = first - last, second - last
        active, clock = latent
        features = torch.cat(
            [
                last,
                change * 8,
                a * 6,
                b * 6,
                (b - a).abs() * 8,
                (last - x[:, :1]).abs() * 5,
                change.abs().mean(-1, keepdim=True) * 10,
            ],
            -1,
        )
        n, t, h, w, _ = features.shape
        phase = self.time(clock)[:, None, :, None, None].expand(n, t, -1, h, w)
        p = F.interpolate(active[:, [0, 1, 3]], (h, w), mode="bilinear")[:, :, None]
        mark = torch.eye(t, device=x.device)[None, :, :, None, None].expand(
            n, -1, -1, h, w
        )
        # RGB 18 + motion 1 + acoustic 8 + activity 1 + horizon 3 = 31.
        inputs = torch.cat([features.permute(0, 1, 4, 2, 3), phase, p, mark], 2)
        coef = (
            self.compare(inputs.flatten(0, 1))
            .softmax(1)
            .permute(0, 2, 3, 1)
            .view(n, t, h, w, 3)
        )
        return (last + coef[..., 1:2] * a + coef[..., 2:] * b).clamp(0, 1), coef
