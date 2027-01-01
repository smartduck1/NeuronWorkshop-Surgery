"""Reproducible CPU bench. Source texts and trained checkpoints stay outside the kit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

REV = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
GUTENBERG = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
SEEDS = (17, 29, 43, 61, 101)
CONTEXT = 16


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corpus(folder, download=False, pair=("austen-emma", "shakespeare-macbeth")):
    path = folder / "gutenberg.zip"
    if not path.exists() and download:
        url = f"https://raw.githubusercontent.com/nltk/nltk_data/{REV}/packages/corpora/gutenberg.zip"
        with urlopen(url, timeout=90) as f:
            body = f.read(10_000_000)
        if hashlib.sha256(body).hexdigest() != GUTENBERG:
            raise ValueError("Corpus digest mismatch")
        with path.open("xb") as f:
            f.write(body)
    if file_hash(path) != GUTENBERG:
        raise ValueError("Use the pinned NLTK corpus")
    data = {}
    with zipfile.ZipFile(path) as z:
        for tag, name in zip(("old", "new"), pair, strict=True):
            raw = z.read(f"gutenberg/{name}.txt").replace(b"\r\n", b"\n")
            x = (
                torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                .long()
                .clamp_max_(127)
            )
            # Split before forming windows, with disjoint characters across partitions.
            data[tag] = x[:-16384].unfold(0, CONTEXT + 2, 1)
            data[tag + "_guard"] = x[-16384:-8192].unfold(0, CONTEXT + 2, 1)
            data[tag + "_test"] = x[-8192:].unfold(0, CONTEXT + 2, 1)
    return data


class Net(nn.Module):
    def __init__(self, n=256):
        super().__init__()
        self.embed = nn.Embedding(128, 16)
        self.a = nn.Linear(256, n)
        self.b = nn.Linear(n, 128)

    def hidden(self, x):
        return F.relu(self.a(self.embed(x).flatten(1)))

    def forward(self, x):
        return self.b(self.hidden(x))


def batch(data, start, count):
    return data[start : start + count, 1:-1], data[start : start + count, -1]


def schedule(data, seed, steps, n=192, replay=0):
    old = torch.Generator().manual_seed(seed + 2300)
    new = torch.Generator().manual_seed(seed + 3700)
    for _ in range(steps):
        recent = data["new"][torch.randint(len(data["new"]), (n,), generator=new)]
        if replay:
            recent[:replay] = data["old"][
                torch.randint(len(data["old"]), (replay,), generator=old)
            ]
        yield recent[:, 1:-1], recent[:, -1]


@torch.no_grad()
def metric(model, data):
    loss = hits = 0
    for chunk in data.split(1024):
        x, y = chunk[:, 1:-1], chunk[:, -1]
        out = model(x)
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite logits")
        loss += F.cross_entropy(out, y, reduction="sum").item()
        hits += (out.argmax(1) == y).sum().item()
    return {
        "nll": loss / len(data),
        "accuracy": hits / len(data),
        "correct": hits,
        "n": len(data),
    }


def tests(model, data):
    return {key: metric(model, data[key + "_test"]) for key in ("old", "new")}


def init_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(data, seed):
    torch.manual_seed(seed)
    m = Net()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(800 + seed)
    for step in range(1600):
        a = data["old"][torch.randint(len(data["old"]), (192,), generator=gen)]
        if step == 1200:
            opt.param_groups[0]["lr"] = 0.001
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(a[:, 1:-1]), a[:, -1])
        loss.backward()
        opt.step()
    return m.eval()


def clone(m):
    return copy.deepcopy(m)


def load(folder, seed):
    result = json.loads((folder / "base.json").read_text(encoding="utf-8"))
    saved = folder / f"model-{seed}.pt"
    if file_hash(saved) != result["runs"][str(seed)]["digest"]:
        raise ValueError("Local model has changed")
    m = Net()
    m.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True))
    return m.eval()


def report(folder, name, runs):
    payload = {
        "corpus": GUTENBERG,
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
        "experiment": name,
        "runs": runs,
    }
    result = folder / f"{name}.json"
    if result.exists():
        raise FileExistsError(result)
    with TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "record"
        p.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(p, result)


def arguments(doc, fetch=False):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("folder", type=Path, help="Local run folder")
    if fetch:
        p.add_argument(
            "--download",
            action="store_true",
            help="Fetch the pinned public text archive",
        )
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    init_cpu()
    return args


def execute(name, func):
    folder = arguments(name).folder
    data = corpus(folder)
    runs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = load(folder, seed)
        runs[seed] = func(model, data, seed)
        print(name, seed, "complete", flush=True)
    report(folder, name, runs)


if __name__ == "__main__":
    args = arguments(__doc__, True)
    data = corpus(args.folder, args.download)
    runs = {}
    for seed in SEEDS:
        m = train(data, seed)
        path = args.folder / f"model-{seed}.pt"
        with path.open("xb") as f:
            torch.save(m.state_dict(), f)
        runs[seed] = {
            "digest": file_hash(path),
            "test": tests(m, data),
            "old_guard": metric(m, data["old_guard"]),
            "new_guard": metric(m, data["new_guard"]),
        }
        print(seed, runs[seed]["test"], flush=True)
    report(args.folder, "base", runs)
