"""Shared audio, phrase and motion examples on the reloaded checkpoint."""

from load196 import *
from joint192 import save_audio
from music194 import soundfile, sample
from scipy.signal import resample_poly
from paint193 import save_image


@torch.no_grad()
def showcase(m, dest):
    dest.mkdir()
    block = m.model.layers[19]
    seed = 48016
    demo = []
    sentences = [
        "The blue cube turns slowly to the left.",
        "The bright star is above the river.",
        "The music stops when the green face returns.",
        "Turn the cube to the right and look again.",
    ]
    for i, s in enumerate(sentences):
        w, stats = m.speak(s, voice=i, seed=seed + i)
        save_audio(dest / f"voice{i}.wav", w)
        raw = mono(dest / f"voice{i}.wav")
        heard = m.transcribe(torch.tensor(raw, device="cuda"))
        demo.append(dict(spoken=s, transcribed=heard, voice=i))
        log("heard", heard)
    write(dest / "voices.json", demo)
    # Music generated from live language activations via inherited cross-attention.
    a = m.album(["classical", "jazz"], 8, seed)
    for k, v in zip(["classical", "jazz"], a):
        soundfile(dest / (k + ".wav"), v)
    log("generated music")
    from theatre196 import produce

    produce(m, dest)


if __name__ == "__main__":
    showcase(load_sense(), Path(sys.argv[1]))
