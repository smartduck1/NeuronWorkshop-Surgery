"""Independent paired follow-up. New fonts and fresh synthetic recordings. No new fitting or changes to the two tested formats."""

from common192 import *
import numpy as np


def prepare(source, out):
    """Supply mono files named 8-0.wav through 8-9.wav and 9-0.wav through 9-9.wav."""
    from teacher import glyph, features
    from scipy.signal import resample_poly
    from scipy.io.wavfile import read as wav_read
    rng = np.random.default_rng(931531)
    x = np.zeros((40, 2254), np.float32)
    for j, font in enumerate(["constan", "corbel"]):
        for i in range(10):
            px = glyph(
                i,
                font,
                rng.uniform(-13, 13),
                *rng.integers(-3, 4, size=2),
                rng.uniform(0.89, 1.04),
            )
            x[j * 10 + i, :256] = np.clip(
                px + rng.normal(0, 0.04, px.shape), 0, 1
            ).flatten()
    for j, v in enumerate([8, 9]):
        for i, name in enumerate(
            "Zero One Two Three Four Five Six Seven Eight Nine".split()
        ):
            rate, wave = wav_read(source / f"{v}-{i}.wav")
            wave = np.asarray(wave, dtype=np.float32)
            if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or not np.any(wave):
                raise ValueError("Expected a non-silent mono WAV")
            a = resample_poly(wave, 8000, rate)
            x[20 + j * 10 + i] = features(a / np.abs(a).max()).flatten()
    with out.open("xb") as f:
        np.savez(
            f, data=x, kinds=np.repeat([0, 1], 20), labels=np.tile(np.arange(10), 4)
        )


def paired(folder, gains, bank, out):
    from continuous192 import (
        load_joint,
        torch,
        sense,
        combine,
        reveal,
        Tied,
        save_audio,
        synth,
    )

    out.mkdir()
    policy = read(gains)
    m = load_joint(folder)
    need(m.digest == policy["model"], "incompatible host")
    w = m.weights()
    data = np.load(bank)
    a = policy["selected"]
    with torch.inference_mode():
        e, l = sense(m, data["kinds"], data["data"])
        probs = combine(e, l, a["a"], a["b"])
        labels = data["labels"]
        rows = []
        for mode in ("isolated", "context"):
            caption = mode == "context"
            z = reveal(m, probs, w, caption)
            for i, u in enumerate(z):
                v = [3, 6][(i // 10) % 2]
                fn = f"{mode}-{i:02}.wav"
                r = dict(
                    i=i,
                    mode=mode,
                    kind=int(data["kinds"][i]),
                    text=("The number is " if caption else "") + str(labels[i]),
                    top=int(probs[i].argmax()),
                    voice=v,
                    seed=992140 + i,
                )
                try:
                    y, q = synth(
                        m.plan,
                        w,
                        u[None],
                        seed=r["seed"],
                        voice=v,
                        steps=6,
                        shared=Tied(m),
                    )
                    save_audio(out / fn, y)
                    r["file"] = fn
                except ValueError as ex:
                    r["error"] = str(ex)
                rows.append(r)
            print(mode, len(rows), flush=True)
    write(out / "panel.json", rows)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*(Path(x) for x in sys.argv[2:]))
    else:
        paired(*(Path(x) for x in sys.argv[1:]))
