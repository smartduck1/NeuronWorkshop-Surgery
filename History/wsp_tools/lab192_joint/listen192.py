"""Independent scored readback. Only the output WAV reaches the recognizer. No expected text, phrase hints or decoding prompts."""

from common192 import *
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import sherpa_onnx
import re, collections


def asr(folder):
    args = {k: str(folder / f"{k}.int8.onnx") for k in ["encoder", "decoder", "joiner"]}
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        **args,
        tokens=str(folder / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=5,
    )


def hear(rec, file):
    sr, w = wavfile.read(str(file))
    need(sr == 44100 and w.dtype == np.int16 and w.ndim == 1, "bad wav")
    z = resample_poly(w.astype(np.float32) / 32768.0, 160, 441)
    s = rec.create_stream()
    s.accept_waveform(16000, z)
    rec.decode_stream(s)
    return s.result.text.strip()


def words(s):
    return re.findall("[a-z0-9]+", s.lower().replace("'", "").replace("’", ""))


def edits(x, y):
    a = list(range(len(y) + 1))
    for i, w in enumerate(x):
        b = [i + 1]
        for j, v in enumerate(y):
            b.append(min(a[j + 1] + 1, b[-1] + 1, a[j] + (v != w)))
        a = b
    return a[-1]


def grade(row, got):
    x = words(row["text"])
    y = words(got)
    return dict(
        **row,
        heard=got,
        n=len(x),
        errors=edits(x, y),
        exact=x == y,
        character_errors=edits("".join(x), "".join(y)),
    )


def score(folder, out, source="panel.json"):
    need(not out.exists(), "choose fresh report")
    items = read(folder / source)
    r = asr(HOME / "NeuronWorkshop/models/asr")
    result = []
    counts = {}
    for row in items:
        rec = grade(row, hear(r, folder / row["file"]) if row.get("file") else "")
        result.append(rec)
        mode = row["mode"]
        t = counts.setdefault(
            mode, dict(errors=0, n=0, exact=0, cases=0, character_errors=0)
        )
        for k in ["errors", "n", "exact", "character_errors"]:
            t[k] += int(rec[k])
        t["cases"] += 1
    for mode, q in counts.items():
        q["wer"] = q["errors"] / max(q["n"], 1)
        print(mode, q)
    write(out, dict(counts=counts, items=result))


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
