"""Download only the pinned public T5-small example to a new or verified folder."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
FILES = {
    "config.json": "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1",
    "generation_config.json": "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a",
    "model.safetensors": "bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer_config.json": "d1e7146101aa96282057f374aa9c3b260fba2109e5990edb1775d6efc70ffa3c",
    "tokenizer.json": "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066",
}


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder):
    for name, expected in FILES.items():
        if file_hash(folder / name) != expected:
            raise ValueError(f"Unexpected example file {name}")


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        for name, expected in FILES.items():
            dest = folder / name
            if dest.exists():
                if file_hash(dest) != expected:
                    raise ValueError(f"Refusing to replace {name}")
                continue
            url = f"https://huggingface.co/google-t5/t5-small/resolve/{REVISION}/{name}"
            path = Path(tmp) / name
            with urlopen(url, timeout=120) as r, path.open("xb") as f:
                for block in iter(lambda: r.read(1024 * 1024), b""):
                    f.write(block)
            if file_hash(path) != expected:
                raise ValueError(f"Digest mismatch for {name}")
            path.rename(dest)
            print("Verified", name)
    verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
