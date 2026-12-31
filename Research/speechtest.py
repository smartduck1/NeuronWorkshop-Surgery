"""Fresh-corpus benchmark for the frozen character models, with exact training-context exclusion."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import torch
from counterpath import panel, tally
from crossbook import KNOWN, advice
from repairs import windows
from study import SEEDS, corpus, file_hash, init_cpu, predict, read, restore, store

SHA = "b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895"
URL = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/inaugural.zip"
RULE = "Every 1801–1897 inaugural address, first 2048 contexts of 32 characters per speech. Remove exact contexts seen anywhere in the eight fitting books."


def getfile(folder, download):
    path = folder / "inaugural.zip"
    if not path.exists() and download:
        with urlopen(URL, timeout=90) as f:
            raw = f.read(2_000_000)
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Inaugural archive digest mismatch")
        with path.open("xb") as f:
            f.write(raw)
    if file_hash(path) != SHA:
        raise ValueError("Invalid inaugural corpus")
    return path


def blocks(folder, path, later=False):
    table = bytes(min(i, 127) for i in range(256))
    sections = {}
    with zipfile.ZipFile(path) as f:
        for name in sorted(f.namelist()):
            if name.endswith(".txt") and (
                (later and int(Path(name).stem[:4]) >= 1901)
                or (not later and name.startswith("inaugural/18"))
            ):
                text = f.read(name).replace(b"\r\n", b"\n").translate(table)
                sections[Path(name).stem] = [
                    text[i : i + 33] for i in range(min(len(text) - 32, 2048))
                ]
    keys = {w[:32] for seq in sections.values() for w in seq}
    if later:
        with zipfile.ZipFile(path) as f:
            for name in f.namelist():
                if name.startswith("inaugural/18") and name.endswith(".txt"):
                    b = f.read(name).replace(b"\r\n", b"\n").translate(table)
                    keys.difference_update(b[j : j + 32] for j in range(len(b) - 31))
    corpus(folder, pair=KNOWN[0])
    with zipfile.ZipFile(folder / "gutenberg.zip") as z:
        for pair in KNOWN:
            for name in pair:
                b = (
                    z.read("gutenberg/" + name + ".txt")
                    .replace(b"\r\n", b"\n")
                    .translate(table)
                )
                keys.difference_update(b[j : j + 32] for j in range(len(b) - 31))
    for name, seq in sections.items():
        yield (
            name,
            torch.tensor([list(w) for w in seq if w[:32] in keys], dtype=torch.long),
        )


@torch.no_grad()
def options(m, x, z, d):
    # The recurrent network is shared by all seeds. The second branch only reduces its signal.
    out, hi = [], []
    for xx, zz, dd in zip(x.split(256), z.split(256), d.split(256), strict=True):
        b, g, h = m.signals(xx)
        guarded = b + torch.relu(g - torch.relu(m.confirm(h)))
        inc = torch.relu(dd - torch.relu(m.veto(h)))
        out.append(guarded + inc)
        hi.append(guarded + inc * (zz.softmax(1) >= 0.99))
    return torch.cat(out), torch.cat(hi)


@torch.no_grad()
def run(folder, download):
    path = getfile(folder, download)
    record = read(folder / "selfrepair/transfer-lock.json")
    lock = folder / "selfrepair/addresses-lock.json"
    store(
        lock,
        {
            "models": record["models"],
            "source": URL,
            "sha256": SHA,
            "rule": RULE,
            "primary": "transfer",
            "extra": "threshold 0.99 on reader probability",
            "comparator": "inhibit",
        },
    )
    rows = list(blocks(folder, path))
    batch = torch.cat([q for _, q in rows])
    x, y = batch[:, :32], batch[:, 32]
    z = predict(
        restore(folder, read(folder / "selfrepair/reader.json")["checkpoint"]), x, 256
    )
    d = advice(z)
    results = {}
    for s in SEEDS:
        m = restore(folder, record["models"][str(s)])
        previous = restore(
            folder,
            read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"],
        )
        guard = predict(previous, x)
        base, lift = panel(previous, x)
        a, c = options(m, x, z, d)
        if not torch.equal(a.argmax(1), predict(m, x, 256).argmax(1)):
            raise ValueError("Factored result differs from export")
        checks = []
        # Independent replay of all 84 observed transitions, not all fitting points.
        old = read(folder / f"selfrepair/{s}/fitting.json")["cases"]
        xx, yy = windows(folder, KNOWN[-1], 32)
        select = [r["id"] for r in old]
        for n in (1, 31, 1024):
            predicted = predict(m, xx[select], n).argmax(1)
            if not torch.equal(predicted, yy[select]):
                raise ValueError("Previous case lost")
            checks.append({"batch": n, "predictions": predicted.tolist()})
        offsets = {}
        i = 0
        for name, block in rows:
            sl = slice(i, i + len(block))
            offsets[name] = {
                k: tally(guard[sl], guard[sl], t[sl], y[sl])
                for k, t in [("transfer", a), ("strict", c)]
            }
            i += len(block)
        results[s] = {
            "replay": checks,
            "per_speech": offsets,
            "vs_native": {
                k: tally(base, base + lift, t, y)
                for k, t in [
                    ("guard", guard),
                    ("transfer", a),
                    ("strict", c),
                    ("reader", z),
                ]
            },
        }
        print("addresses", s, len(y), flush=True)
    store(
        folder / "selfrepair/addresses.json",
        {"lock": file_hash(lock), "scores": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    init_cpu()
    run(args.folder.resolve(), args.download)
