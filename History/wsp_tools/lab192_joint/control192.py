"""Equal-noise donor control. Uses original character conditioning and all unfactored operators in the validated Torch lowering."""

from common192 import *
from machine192 import synth, torch
from safetensors.torch import load_file
from safetensors import safe_open
from scipy.io import wavfile


def run(plain, panel, out):
    out.mkdir()
    w = load_file(plain / "body.safetensors")
    plan = read(plain / "program.json")
    with safe_open(plain / "train-only.safetensors", framework="pt") as f:
        alphabet = f.metadata()["abc"]
        table = f.get_tensor("target")
    rows = []
    for r in read(panel / "panel.json"):
        if r["mode"] not in ("fitted", "repeat"):
            continue
        chars = table[[alphabet.index(ch) for ch in "<en>" + r["text"] + "</en>"]][None]
        y, metadata = synth(plan, w, chars, voice=r["voice"], seed=r["seed"])
        file = r["file"]
        with (out / file).open("xb") as h:
            wavfile.write(
                h,
                44100,
                (y / max(float(y.abs().max()) * 1.02, 1) * 32767)
                .round()
                .short()
                .numpy(),
            )
        rows.append(
            dict(
                metadata,
                text=r["text"],
                i=r["i"],
                mode="control-" + r["mode"],
                seed=r["seed"],
                voice=r["voice"],
                file=file,
            )
        )
    write(out / "panel.json", rows)


if __name__ == "__main__":
    run(*(Path(x) for x in sys.argv[1:]))
