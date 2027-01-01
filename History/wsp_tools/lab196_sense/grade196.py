"""One-speaker benchmark using a user-supplied speech recognizer for scoring."""

from base196 import *
from listen192 import grade, asr, hear
import numpy as np, pyarrow.parquet as pq, soundfile as sf, io


def prepare():
    data = pq.read_table(SITE / "reading.parquet").to_pylist()
    waves = {}
    records = []
    for i, z in enumerate(data):
        x, sr = sf.read(io.BytesIO(z["audio"]["bytes"]), dtype="float32")
        need(sr == 16000 and len(x) < 480000, "rate/duration")
        waves["a" + str(i)] = x
        records.append(dict(text=z["text"], speaker=z["speaker_id"], id=z["id"]))
    with (SITE / "reading.npz").open("xb") as file:
        np.savez(file, **waves)
    write(
        SITE / "reading.json",
        dict(
            source=sha(SITE / "reading.parquet"),
            waves=sha(SITE / "reading.npz"),
            records=records,
        ),
    )


def run(folder, demo, out):
    data = read(SITE / "reading.json")
    rows = read(folder / "asr.json")
    result = []
    for r, h in zip(data["records"], rows, strict=True):
        need(r["id"] == h["id"], "unpaired")
        result.append(grade(dict(text=r["text"], id=r["id"]), h["heard"]))
    rec = asr(Path.home() / "NeuronWorkshop/models/asr")
    items = read(demo / "voices.json")
    sc = [
        grade({"text": r["spoken"]}, hear(rec, demo / f"voice{i}.wav"))
        for i, r in enumerate(items)
    ]
    write(
        out,
        dict(
            errors=sum(x["errors"] for x in result),
            words=sum(x["n"] for x in result),
            utterances=len(result),
            speakers=len({q["speaker"] for q in data["records"]}),
            independent=sc,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        run(*map(Path, sys.argv[1:]))
