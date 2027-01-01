"""Direct RGB predictions from visual history, a predicted acoustic state and a shared Dory layer. No flow, object coordinates or motion equations."""

from echo197 import *

STEPS = [12, 15, 18]


def context(layer, core, temporal, x):
    first = core(layer, x)
    _, activity, level, clock = revise(first, temporal(layer, x))
    return (activity - activity.mean(-1, keepdim=True)).reshape(
        -1, 6, 18, 32
    ), torch.cat([clock.log_softmax(1), level], 1)


def conv(a, b, d=1, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, d, dilation=d), nn.GroupNorm(4, b), nn.SiLU()
    )


class Future(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = conv(18, 24, s=2)
        self.local = conv(24, 32, s=2)
        self.cast = nn.Sequential(
            nn.AvgPool2d(2), nn.Conv2d(38, 8, 1), nn.SiLU(), nn.Flatten()
        )
        self.path = nn.Sequential(
            nn.Linear(8 * 9 * 16 + 40, 192), nn.SiLU(), nn.Linear(192, 2560)
        )
        self.decode = nn.Sequential(
            nn.Linear(2560, 128), nn.SiLU(), nn.Linear(128, 4 * 18 * 32)
        )
        self.spatial = nn.Sequential(
            conv(42, 48),
            conv(48, 48, 2),
            conv(48, 48, 4),
            conv(48, 32, 2),
            conv(32, 32),
        )
        self.finish = nn.Sequential(
            conv(56, 32), conv(32, 32), nn.Conv2d(32, 36, 3, 1, 1), nn.PixelShuffle(2)
        )
        self.finish[-2].weight.data.mul_(0.01)
        self.finish[-2].bias.data.zero_()

    def forward(self, block, v, latent, mode="full"):
        x = v.float().permute(0, 1, 4, 2, 3) / 255.0
        history = x.mean(2)
        features = torch.cat(
            [x[:, 0], x[:, -2], x[:, -1], (history[:, 2:] - history[:, 1:-1]) * 4], 1
        )
        low = self.early(features)
        activity, audio = latent
        if mode == "shuffle":
            activity = activity.roll(1, 0)
            audio = audio.roll(1, 0)
        if mode == "audio":
            audio = audio.roll(1, 0)
        mid = torch.cat([self.local(low), activity], 1)
        q = self.path(torch.cat([self.cast(mid), audio], 1))
        imagine = self.decode(Inner.cross(block, q)).view(-1, 4, 18, 32)
        if mode == "mute":
            imagine = torch.zeros_like(imagine)
        y = self.spatial(torch.cat([mid, imagine], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        delta = self.finish(torch.cat([low, y], 1)).view(len(v), 3, 3, 72, 128)
        return (x[:, -1:] + delta).permute(0, 1, 3, 4, 2).clamp(0, 1)
