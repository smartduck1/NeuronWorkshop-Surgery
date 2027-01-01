"""Shared experiment inputs, checkpoint ledger and reproducibility contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lab"))
from bench import Net, corpus, file_hash, init_cpu
from confirm import PAIR, SEEDS

__all__ = [
    "BLIND",
    "PAIR",
    "ROOT",
    "SEEDS",
    "chain_module",
    "corpus",
    "file_hash",
    "freeze",
    "panels",
    "predict",
    "read",
    "restore",
    "setup",
    "store",
]

BLIND = ("austen-sense", "bryant-stories")


def setup(title):
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    init_cpu()
    args.folder.mkdir(parents=True, exist_ok=True)
    return args.folder.resolve()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def store(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        if read(p) != json.loads(json.dumps(obj)):
            raise FileExistsError(f"Conflicting prior result at {p}")
        return
    with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
        f = Path(tmp) / "record"
        f.write_text(
            json.dumps(obj, allow_nan=False, indent=1) + "\n", encoding="utf-8"
        )
        os.replace(f, p)


def freeze(folder, m, name):
    path = folder / (name + ".safetensors")
    path.parent.mkdir(exist_ok=True, parents=True)
    state = {k: w.detach().contiguous() for k, w in m.state_dict().items()}
    if not all(torch.isfinite(w).all() for w in state.values()):
        raise ValueError("Nonfinite checkpoint")
    if path.exists():
        old = load_file(str(path))
        if old.keys() != state.keys() or not all(
            torch.equal(old[k], v) for k, v in state.items()
        ):
            raise FileExistsError("Checkpoint collision")
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / "checkpoint"
            save_file(state, str(f))
            os.replace(f, path)
    return {
        "file": path.relative_to(folder).as_posix(),
        "sha256": file_hash(path),
        "width": m.rnn.hidden_size if hasattr(m, "rnn") else m.a.out_features,
    }


def restore(folder, record):
    path = (folder / record["file"]).resolve()
    if not path.is_relative_to(folder.resolve()) or file_hash(path) != record["sha256"]:
        raise ValueError("Untrusted path or checkpoint digest mismatch")
    with torch.random.fork_rng():
        if record.get("kind") == "agreement":
            from agreement import Agreement

            m = Agreement(record["classes"])
        elif record.get("kind") == "selective":
            from focus import Selective

            m = Selective(record["classes"])
        elif record.get("kind") == "reader":
            from crossbook import Reader

            m = Reader()
        elif record.get("kind") == "transfer":
            from crossbook import ExtendedCheck

            m = ExtendedCheck()
        elif record.get("kind") == "resilient":
            from healing import Resilient

            m = Resilient(record["width"])
        elif record.get("kind") == "checked":
            from counterpath import Checked

            m = Checked(record["mode"])
        elif record.get("kind") == "rectified":
            from threshold import Rectified

            m = Rectified()
        elif record.get("context", 16) == 16:
            m = Net(record["width"])
        else:
            from repairs import Extended

            m = Extended(record["width"], record["context"])
        m.load_state_dict(load_file(str(path)))
    return m.eval()


def panels(data, part="test"):
    return torch.cat([data[k + "_" + part] for k in ("old", "new")])


@torch.no_grad()
def predict(model, inputs, batch=1024):
    return torch.cat([model(part) for part in inputs.split(batch)])


def chain_module():
    # Import the original Workshop implementation directly from its versioned archive.
    import importlib

    source = ROOT / "NeuronWorkshop-208.zip"
    if not source.exists():
        # The public checkout ships the exact Chain Trace source from the original archive.
        import types
        provider = ROOT.parent / "NeuronWorkshop" / "wsp_tools" / "wsp_chaintrace.py"
        target = provider.read_bytes().replace(b"\r\n", b"\n")
        checksum = hashlib.sha256(target).hexdigest()
        if checksum != "6f47a5f6710935ce4cb975705b010d8a44c340d604a278e2ef47f1fea684dd24":
            raise ValueError("Unexpected Chain Trace source")
        module = types.ModuleType("wsp_chaintrace")
        module.__file__ = str(provider)
        exec(compile(target, str(provider), "exec"), module.__dict__)
        return module, checksum
    if (
        file_hash(source)
        != "40a9b9d3b53b76c19be97fa14f016aec1ce9533f19100cb0c6f7eeee7919c847"
    ):
        raise ValueError("Workshop archive mismatch")
    with zipfile.ZipFile(source) as z:
        target = z.read("NeuronWorkshop/wsp_tools/wsp_chaintrace.py")
    sys.path.insert(0, str(source) + os.sep + "NeuronWorkshop" + os.sep + "wsp_tools")
    try:
        module = importlib.import_module("wsp_chaintrace")
        if not module.__file__.startswith(str(source)):
            raise RuntimeError("Unexpected Chain Trace provider")
        return module, hashlib.sha256(target).hexdigest()
    finally:
        sys.path.pop(0)
