"""Cross-interpreter PyTorch state-dict recovery. Runs with temporary CPU tensors.

Run from the Workshop source folder. Supply a second Python environment
containing only NumPy via --editor for a fully independent storage test.
The producer and final reader require torch. Only locally generated
state dictionaries are opened with the trust flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def edit(d):
    from workshop_core import Project
    from workshop_core.history import undo, verify_bake

    j = Project(d / "base", d / "history", trusted=True)
    assert j.model.direct and j.model.format == "torch-directory"
    assert not j.model.slots["mask"].editable and not j.model.slots["alias"].editable
    assert not j.model.slots["transpose"].editable
    ops = [
        dict(target="fc.weight", op="add", slice=[999, 7], value=0.5),
        dict(target="fc.bias", op="add", slice=[3], value=0.25),
        dict(target="gain", op="add", slice=[0], value=0.125),
    ]
    r = j.stage({"edits": ops})
    j.bake(r, d / "packed", weights_only=True)
    _, m = verify_bake(d / "packed", trusted=True)
    assert m.direct
    assert "torch" not in sys.modules
    assert undo(d / "packed", j.root, d / "recovered", trusted=True)["exact_files"]
    return r


def trial(editor):
    from collections import OrderedDict

    import torch

    torch.set_num_threads(1)
    torch.manual_seed(93)
    state = torch.nn.Linear(320, 1050).state_dict()
    mask = torch.arange(200, dtype=torch.float32)
    shard = OrderedDict(
        [
            ("fc.weight", state["weight"]),
            ("fc.bias", state["bias"]),
            ("mask", mask),
            ("alias", mask),
        ]
    )
    shard._metadata = state._metadata
    other = {
        "gain": torch.tensor([2.0, 3.0], dtype=torch.bfloat16),
        "transpose": torch.arange(15).reshape(3, 5).t(),
        "empty": torch.empty(0),
    }
    last = {"temp": torch.arange(6, dtype=torch.float64)}
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        root = d / "base"
        root.mkdir()
        mapping = {}
        for n, data in enumerate([shard, other, last], 1):
            name = f"pytorch_model-{n:05d}-of-00003.bin"
            torch.save(data, root / name)
            mapping.update({k: name for k in data})
        (root / "pytorch_model.bin.index.json").write_text(
            json.dumps({"weight_map": mapping})
        )
        (root / "config.json").write_text('{"model_type":"test"}')
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        hashes = {p.name: h(p) for p in root.iterdir()}
        result = subprocess.run(
            [
                editor,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--local-trial",
                str(d),
            ],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        print(result.stdout.strip())
        expected = {**shard, **other, **last}
        check = {k: v.clone() for k, v in expected.items()}
        check["fc.weight"][999, 7] += 0.5
        check["fc.bias"][3] += 0.25
        check["gain"][0] += 0.125
        for name, ref in (("packed", check), ("recovered", expected)):
            path = d / name / "model"
            actual = {}
            for filename in sorted(set(mapping.values())):
                with zipfile.ZipFile(path / filename) as arc:
                    assert arc.testzip() is None
                state_dict = torch.load(
                    path / filename, weights_only=True, map_location="cpu", mmap=True
                )
                if "fc.weight" in state_dict:
                    assert state_dict._metadata == shard._metadata
                actual.update(state_dict)
            assert sorted(actual) == sorted(ref)
            assert actual["alias"].data_ptr() == actual["mask"].data_ptr()
            assert actual["transpose"].stride() == expected["transpose"].stride()
            for k in actual:
                torch.testing.assert_close(actual[k], ref[k], rtol=0, atol=0)
            if name == "recovered":
                assert {p.name: h(p) for p in path.iterdir()} == hashes
            else:
                assert h(path / mapping["temp"]) == hashes[mapping["temp"]]
            del actual, state_dict
        assert {p.name: h(p) for p in root.iterdir()} == hashes
        return dict(
            tensors=len(expected),
            changes=3,
            files=len(hashes),
            shards=3,
            exact_files=True,
            native_tensor_mismatches=0,
        )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", default=sys.executable)
    parser.add_argument("--local-trial", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.local_trial:
        revision = edit(args.local_trial)
        print(
            json.dumps(
                dict(
                    python=sys.version.split()[0],
                    numpy=np.__version__,
                    uses_torch="torch" in sys.modules,
                    revision=revision,
                )
            )
        )
    else:
        print(json.dumps(trial(args.editor)))
