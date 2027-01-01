"""New character-level challenge for the five previous reader checkpoints. Never feed a target to the scorer."""

import csv
import random
import zipfile

import torch
from crossbook import advice
from deep_data import HASH, arguments, getfile, roster
from deep_fit import digest, save
from preview import Slice
from risk import features
from speechtest import getfile as addresses
from study import ROOT, SEEDS, corpus, predict, read, restore, store


def bodies(folder, split):
    path = folder / (split + ".csv")
    getfile(path, "", HASH[split], False)
    with path.open(encoding="utf8", newline="") as f:
        for j, r in enumerate(csv.reader(f)):
            yield j, bytes(min(v, 127) for v in r[2].encode("utf8"))


def material(folder):
    groups = roster(folder)
    dev = {i for i, _ in groups["reference"][-1100:]}
    banned = {i for k in ("blind", "reserve", "future") for i, _ in groups[k]}
    candidates = [i for i in range(7600) if i not in banned]
    random.Random(50471).shuffle(candidates)
    hold = set(candidates[:1100])
    separated = {}
    reference = []
    for k, split, chosen in (("calibration", "train", dev), ("fresh", "test", hold)):
        for i, text in bodies(folder, split):
            if i in chosen:
                for j in range(32, min(len(text), 160)):
                    x = text[j - 32 : j]
                    if x not in separated:
                        separated[x] = (k, text[j])
            elif split == "train":
                reference.append(text)
    # Drop contexts that occur anywhere in reference text or in the data used to train the earlier models.
    for text in reference:
        for j in range(len(text) - 31):
            separated.pop(text[j : j + 32], None)
    for fn in ("gutenberg.zip", "inaugural.zip"):
        with zipfile.ZipFile(folder / fn) as z:
            for name in z.namelist():
                if name.endswith(".txt"):
                    data = (
                        z.read(name)
                        .replace(b"\r\n", b"\n")
                        .translate(bytes(min(v, 127) for v in range(256)))
                    )
                    for j in range(len(data) - 31):
                        separated.pop(data[j : j + 32], None)
    blocks = {}
    for k in ("calibration", "fresh"):
        x = [(p, v) for p, (g, v) in separated.items() if g == k]
        blocks[k] = (
            torch.tensor([list(p) for p, _ in x], dtype=torch.long),
            torch.tensor([v for _, v in x]),
        )
    return blocks, reference


def load_parent(s):
    p = ROOT / "sample"
    entry = read(ROOT / "evidence/feedback/lock.json")["models"][str(s)]
    return restore(
        p,
        {
            **entry,
            "file": "revised.safetensors" if s == 157 else f"prior-{s}.safetensors",
        },
    )


def collect(folder, k, x):
    rec = folder / f"transform/byte-{k}-inputs.json"
    if rec.exists():
        if read(rec)["x"] != digest(x):
            raise ValueError("Prefix mismatch")
        return
    aux = restore(
        ROOT / "sample",
        {
            **read(ROOT / "evidence/forecast/witness.json")["checkpoint"],
            "file": "witness.safetensors",
        },
    )
    z = predict(load_parent(SEEDS[0]).reader, x, 256)
    d = advice(z)
    records = {}
    for s in SEEDS:
        m = load_parent(s)
        picks = []
        starts = []
        hidden = []
        for i in range(0, len(x), 256):
            sl = slice(i, i + 256)
            a, g, h = m.signals(x[sl])
            b = a + torch.relu(g - torch.relu(m.confirm(h)))
            after = b + torch.relu(d[sl] - torch.relu(m.veto(h)))
            mask = b.argmax(1) != after.argmax(1)
            picks.append(i + mask.nonzero().flatten())
            starts.append(b[mask])
            hidden.append(h[mask])
        pos = torch.cat(picks)
        p = Slice.capture(m.veto, torch.cat(hidden), torch.cat(starts), z[pos])
        f, _ = features(p, x[pos], aux)
        if not torch.equal(p.forecast(), p.rival):
            raise ValueError("Mismatched candidate")
        items = {
            "pos": pos,
            "left": p.left,
            "right": p.rival,
            "feature": torch.from_numpy(f),
        }
        records[s] = save(folder, f"cache/{k}-{s}", items)
        print("Reader switches", k, s, len(pos), flush=True)
    store(rec, {"x": digest(x), "n": len(x), "records": records})


def run(a):
    corpus(a.folder, download=a.download)
    addresses(a.folder, a.download)
    torch.set_num_threads(2)
    blocks, _ = material(a.folder)
    for k, (x, y) in blocks.items():
        collect(a.folder, k, x)
        # Kept outside the distribution. Prediction reads only the calibration continuations.
        save(a.folder, "cache/" + k + "-actual", {"target": y})


if __name__ == "__main__":
    run(arguments(__doc__))
