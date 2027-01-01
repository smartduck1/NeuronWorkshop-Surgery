from base198 import *
from voicegate198 import VoiceGate, Segmenter, VoiceFilter
from safetensors.torch import load_file
from types import SimpleNamespace
from scipy.io import wavfile
from scipy.signal import resample_poly
import numpy as np, time, torch


def mono(path):
    sr, x = wavfile.read(path)
    return resample_poly(x.astype("f") / 32768.0, 16000, sr)


def battery(dest):
    torch.set_num_threads(1)
    net = VoiceGate().eval()
    net.load_state_dict(load_file(FLOW / "detector/weights.safetensors"))
    layer = SimpleNamespace(detector=net)
    if "--filtered" in sys.argv:
        layer.voicefilter = VoiceFilter().eval()
        layer.voicefilter.load_state_dict(
            load_file(FLOW / "voicefilter/weights.safetensors")
        )
    s = Segmenter(SimpleNamespace(model=SimpleNamespace(layers={19: layer})))
    root = FLOW.parent.parent / "outputs/DorySense-196/media"
    cases = {
        f.name: mono(f)
        for f in [
            *root.glob("voice?.wav"),
            FLOW / "duplex/interrupt.wav",
            root / "classical.wav",
            root / "jazz.wav",
            root / "impacts.wav",
        ]
    }
    cases["silence"] = np.zeros(32000, "f")
    cases["noise"] = np.random.default_rng(198).normal(0, 0.05, 32000).astype("f")
    for k in ["p_ring", "m_coin", "p_doll"]:
        cases[k] = mono(WORLD / f"revised/{k}/observed.wav")
    rows = {}
    timing = []
    for name, w in cases.items():
        s.reset()
        events = []
        for i, v in enumerate(
            np.pad(w, (1600, 16000))[: ((len(w) + 17600) // 512) * 512].reshape(-1, 512)
        ):
            t = time.monotonic()
            event, clip = s.push(v)
            timing.append(time.monotonic() - t)
            if event:
                events.append([i, event])
        rows[name] = events
    log(rows)
    write(
        dest,
        dict(
            tests=rows,
            p95_ms=float(np.quantile(timing, 0.95) * 1000),
            frames=len(timing),
        ),
    )


if __name__ == "__main__":
    battery(Path(sys.argv[1]))
