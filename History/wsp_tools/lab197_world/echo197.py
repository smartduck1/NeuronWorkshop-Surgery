"""A second, temporal-only pathway. Input differences are generic, without a known object, trajectory, or gravity term."""

from fall197 import *


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(10 * (36 + 32 + 2), 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(192, 2560),
        )
        self.hidden = nn.Sequential(nn.Linear(2560, 128), nn.SiLU())
        self.align = nn.Linear(128, 20)
        self.clock = nn.Linear(128, 20)
        self.map = nn.Linear(128, 6 * 18 * 32)

    def forward(self, block, x):
        diff = (x[:, 1:].float() - x[:, :-1].float()).abs().mean(-1) / 255.0
        d = diff.square().mul(15.0).clamp(max=2.0)
        axis1 = F.avg_pool1d(d.mean(-1), 2)
        axis2 = F.avg_pool1d(d.mean(-2), 4)
        strength = torch.stack([d.mean((-2, -1)), d.amax((-2, -1))], -1)
        feature = torch.cat([axis1, axis2, strength], -1)
        feature = F.pad(feature, (0, 0, 0, 10 - feature.size(1))).flatten(1)
        state = self.hidden(
            Inner.cross(block, self.project(F.normalize(feature, dim=1) * 24))
        )
        return self.align(state), self.clock(state), self.map(state).view(-1, 6, 576)


def revise(first, later):
    mag, map0, envelope = first
    timings, clock, mapdelta = later
    energy = envelope.mean(-1, keepdim=True) + timings - timings.mean(-1, keepdim=True)
    change = energy - envelope
    # Transport the predicted dynamics across frequency channels in log power space.
    shifted = mag + F.interpolate(
        change[:, None], size=50, mode="linear", align_corners=False
    )
    return shifted, map0 + 0.7 * mapdelta, energy, clock
