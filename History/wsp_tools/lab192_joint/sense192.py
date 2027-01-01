"""Speak one digit from an image or WAV. The experimental path is restricted to isolated digits."""

from continuous192 import *
from scipy.io import wavfile
from scipy.signal import resample_poly
from PIL import Image
from teacher import features


def prepare(path, is_audio):
    x = np.zeros((1, 2254), np.float32)
    if is_audio:
        sr, v = wavfile.read(str(path))
        need(0 < sr <= 192000 and 0 < len(v) <= 5 * sr, "use a short clip")
        y = v.astype("float32")
        if v.dtype == np.uint8:
            y -= 128
        if y.ndim == 2:
            y = y.mean(1)
        y = resample_poly(y, 8000, sr)
        need(np.isfinite(y).all() and float(y.std()) > 1e-5, "empty waveform")
        x[0] = features(y / np.max(np.abs(y))).flatten()
    else:
        with Image.open(path) as im:
            y = (
                np.asarray(
                    im.convert("L").resize((16, 16), Image.Resampling.LANCZOS),
                    dtype=np.float32,
                )
                / 255.0
            )
        need(float(y.std()) > 0.02, "blank image")
        if np.concatenate([y[0], y[-1], y[:, 0], y[:, -1]]).mean() > 0.5:
            y = 1 - y
        x[0, :256] = y.flatten()
    return x


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("gains", type=Path)
    p.add_argument("out", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=Path)
    g.add_argument("--wav", type=Path)
    p.add_argument("--voice", type=int, default=0)
    p.add_argument("--seed", type=int, default=192)
    a = p.parse_args()
    need(not a.out.exists(), "choose new output")
    settings = read(a.gains)
    raw = prepare(a.image or a.wav, bool(a.wav))
    m = load_joint(a.model)
    need(m.digest == settings["model"], "different checkpoint")
    wave, data = direct(m, int(bool(a.wav)), raw, settings["selected"], a.voice, a.seed)
    data.update(
        model=m.digest,
        source=sha(a.image or a.wav),
        mode="sound" if a.wav else "image",
        seed=a.seed,
        voice=a.voice,
    )
    a.out.mkdir(parents=True)
    save_audio(a.out / "spoken.wav", wave)
    write(a.out / "receipt.json", data)
    print("Saved to", a.out)


if __name__ == "__main__":
    main()
