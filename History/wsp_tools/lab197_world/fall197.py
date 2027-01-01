"""Visual-only prediction of future movement and impact spectra using the shared language weights."""

from base197 import *
from links196 import *


class Fall(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(18, 32, 5, 2, 2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.GroupNorm(4, 64),
            nn.SiLU(),
        )
        self.write = nn.Sequential(
            nn.AdaptiveAvgPool2d((5, 8)),
            nn.Flatten(),
            nn.Linear(64 * 5 * 8, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(192, 2560),
        )
        self.shared = nn.Sequential(nn.Linear(2560, 256), nn.LayerNorm(256), nn.SiLU())
        self.sound = nn.Linear(256, 32 * 50)
        self.motion = nn.Linear(256, 6 * 18 * 32)
        self.energy = nn.Linear(256, 20)

    def forward(self, block, prefix):
        # Only the observed prefix enters the model. All heads share the same inferred scene state.
        n, t, h, w, c = prefix.shape
        need(5 <= t <= 11 and c == 3, "5 to 11 frames")
        x = prefix.float().permute(0, 1, 4, 2, 3) / 255.0
        d = x.mean(2)
        diff = (d[:, 1:] - d[:, :-1]) * 5
        seen = d.new_full((n, 1, h, w), t / 11.0)
        v = torch.cat(
            [
                x[:, 0],
                x[:, -1],
                d[:, -1:] - d[:, :1],
                F.pad(diff, (0, 0, 0, 0, 0, 11 - t)),
                seen,
            ],
            1,
        )
        features = self.backbone(v)
        latent = self.shared(Inner.cross(block, self.write(features)))
        return (
            self.sound(latent).reshape(n, 32, 50),
            self.motion(latent).reshape(n, 6, 18 * 32),
            self.energy(latent),
        )


def to_wave(log_spectrum, seed=7041, iterations=24):
    # Deterministic phase reconstruction from predicted magnitudes only. No waveform retrieved.
    mag = log_spectrum.exp().clamp(max=40.0)
    mag = F.interpolate(
        mag[:, None], size=(129, 51), mode="bilinear", align_corners=False
    )[:, 0]
    gen = torch.Generator(device=mag.device).manual_seed(seed)
    unit = torch.polar(
        torch.ones_like(mag),
        torch.rand(mag.shape, device=mag.device, generator=gen) * 6.2831853,
    )
    window = torch.hann_window(256, device=mag.device)
    for _ in range(iterations):
        signal = torch.istft(mag * unit, 256, 128, window=window, length=6400)
        z = torch.stft(signal, 256, 128, window=window, return_complex=True)
        unit = z / z.abs().clamp_min(1e-6)
    return signal
