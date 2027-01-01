"""A continuous early acoustic route. No transcript is used in the motion path."""

from links196 import *
from model193 import DoryConfig
from transformers import WhisperConfig, WhisperForConditionalGeneration
from scipy.signal import resample_poly
from scipy.io import wavfile
import io

WORDS = ["left", "right", "up", "down", "go", "stop", "yes", "no"]


def speech_bank(path=None):
    path = whisper_source() if path is None else path
    cfg = WhisperConfig.from_pretrained(str(path), local_files_only=True)
    cfg._attn_implementation = "eager"
    model = WhisperForConditionalGeneration(cfg)
    bank = load_file(path / "model.safetensors")
    missing, bad = model.load_state_dict(bank, strict=False)
    need(
        not bad and set(missing) <= set(["proj_out.weight"]),
        "incompatible Whisper weights",
    )
    model.tie_weights()
    return model.cuda().half().eval().requires_grad_(False)


def filters():
    x = torch.tensor(read(whisper_source() / "preprocessor_config.json")["mel_filters"])
    if x.shape == (201, 80):
        x = x.T
    need(x.shape == (80, 201), "mel filters")
    return x.float().contiguous()


def mono(source):
    rate, s = wavfile.read(source)
    need(
        8000 <= rate <= 96000 and s.ndim in [1, 2] and s.dtype.kind in "if",
        "expected PCM or float waveform",
    )
    scale = float(-np.iinfo(s.dtype).min) if s.dtype.kind == "i" else 1.0
    x = s.astype(np.float32) / scale
    if x.ndim == 2:
        x = x.mean(1)
    need(len(x) > 10 and np.isfinite(x).all(), "invalid recording")
    if rate != 16000:
        x = resample_poly(x, 16000, rate)
    return x


def spectrogram(wave, mel):
    w = torch.hann_window(400, device=wave.device)
    st = torch.stft(wave.float(), 400, 160, window=w, return_complex=True)
    x = (mel @ st[:, :, :-1].abs().square()).clamp_min(1.0e-10).log10()
    return (torch.maximum(x, x.amax((1, 2), keepdim=True) - 8.0) + 4.0) * 0.25


@torch.no_grad()
def acoustic(encoder, mel, wave):
    # Run the donated blocks at the native 10 ms frame rate with the matching positional prefix.
    z = spectrogram(wave, mel)
    h = F.gelu(encoder.conv2(F.gelu(encoder.conv1(z.half())))).transpose(1, 2)
    h = h + encoder.embed_positions.weight[None, : h.size(1)]
    out = []
    for i, layer in enumerate(encoder.layers):
        h = layer(h, None)
        if i in [1, 2, 3]:
            t = F.layer_norm(h.float(), (384,))
            out.extend([t.mean(1), t.std(1)])
    return torch.cat(out, -1)


def window(x):
    y = np.zeros(20480, "float32")
    n = min(len(x), len(y))
    y[1600 : 1600 + n] = x[:n] if n <= 18880 else x[:18880]
    return y


class Hearing(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(2304))
        self.register_buffer("scale", torch.ones(2304))
        self.lift = nn.Sequential(
            nn.Linear(2304, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.17),
            nn.Linear(192, 2560),
        )
        self.read = nn.Linear(2560, 28)
        self.motor = nn.Linear(2560, 3)

    def forward(self, shared, x):
        h = self.lift(((x - self.mu) / self.scale).clamp(-6, 6))
        inside = Inner.cross(shared, h)
        return self.read(inside), self.motor(inside)
