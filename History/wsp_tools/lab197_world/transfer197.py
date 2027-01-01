"""Learn which patches can transport appearance to a future site. No geometry labels or trajectory templates."""

from future197 import *


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = conv(21, 32, s=2)
        self.second = conv(32, 48, s=2)
        self.emit = nn.Sequential(nn.Conv2d(54, 8, 1), nn.AvgPool2d(2), nn.Flatten())
        self.route = nn.Sequential(
            nn.Linear(8 * 9 * 16 + 40, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 2560),
        )
        self.returned = nn.Sequential(
            nn.Linear(2560, 96), nn.SiLU(), nn.Linear(96, 8 * 18 * 32)
        )
        self.process = nn.Sequential(
            conv(62, 64),
            conv(64, 64, 2),
            conv(64, 64, 3),
            conv(64, 64, 2),
            conv(64, 64),
        )
        self.query = nn.Conv2d(64, 3 * 16, 1)
        self.key = nn.Conv2d(48, 16, 1)
        self.prompt = nn.Sequential(nn.Linear(40, 64), nn.SiLU(), nn.Linear(64, 64))
        self.encode = nn.Sequential(
            conv(64, 48), nn.Conv2d(48, 32, 1), nn.PixelShuffle(2)
        )
        self.finish = nn.Sequential(
            conv(8 + 32 + 9, 48),
            conv(48, 48),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, block, v, latent, mode="full"):
        x = v.float().permute(0, 1, 4, 2, 3) / 255.0
        n = len(x)
        history = x.mean(2)
        # Generic temporal background estimate uses only observed pixels.
        anchor = x[:, ::2].median(1).values
        foreground = x[:, -1] - anchor
        features = torch.cat(
            [
                anchor,
                x[:, -2],
                x[:, -1],
                foreground * 4,
                (history[:, 2:] - history[:, 1:-1]) * 5,
            ],
            1,
        )
        low = self.first(features)
        activity, audio = latent
        if mode == "shuffle":
            activity = activity.roll(1, 0)
            audio = audio.roll(1, 0)
        if mode == "audio":
            audio = audio.roll(1, 0)
        base = self.second(low)
        mid = torch.cat([base, activity], 1)
        q = self.route(torch.cat([self.emit(mid), audio], 1))
        imagine = self.returned(Inner.cross(block, q)).view(n, 8, 18, 32)
        if mode == "mute":
            imagine = torch.zeros_like(imagine)
        ctx = self.process(torch.cat([mid, imagine], 1))
        ctx = ctx * (1 + self.prompt(audio).tanh()[:, :, None, None])
        queries = self.query(ctx).view(n, 3, 16, 576).transpose(2, 3)
        keys = self.key(base).flatten(2)
        attn = (queries @ keys[:, None] * 0.25).softmax(-1)
        value = F.avg_pool2d(foreground, 4).flatten(2).transpose(1, 2)
        moved = (attn @ value[:, None]).transpose(2, 3).reshape(n, 9, 18, 32)
        if mode == "no_transport":
            moved = moved * 0
        detail = self.finish(
            torch.cat(
                [
                    self.encode(ctx),
                    low,
                    F.interpolate(moved, scale_factor=2, mode="bilinear") * 4,
                ],
                1,
            )
        ).view(n, 3, 4, 72, 128)
        blend = detail[:, :, 3:].sigmoid()
        correction = detail[:, :, :3] * 0.2 + F.interpolate(
            moved, scale_factor=4, mode="bilinear"
        ).view(n, 3, 3, 72, 128)
        return (
            (anchor[:, None] + blend * foreground[:, None] + correction)
            .permute(0, 1, 3, 4, 2)
            .clamp(0, 1)
        )
