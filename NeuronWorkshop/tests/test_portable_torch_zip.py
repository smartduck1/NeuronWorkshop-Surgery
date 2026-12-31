"""Torch archive integrity and zero native-dependency editing of ordinary states."""

from __future__ import annotations

import json
import struct
import tempfile
import zipfile
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from workshop_core import Project, open_model
from workshop_core.history import undo, verify_bake
from workshop_core.state_index import state_index


def string(x):
    b = x.encode("utf8")
    return b"X" + struct.pack("<I", len(b)) + b


def dense(name, key):
    # Literal protocol 2. No torch or pickle runtime required for the fixture.
    storage = (
        string("storage")
        + b"ctorch\nFloatStorage\n"
        + string(key)
        + string("cpu")
        + b"K\x08"
    )
    desc = (
        b"ctorch._utils\n_rebuild_tensor_v2\n(("
        + storage
        + b"tQK\x00K\x02K\x04\x86K\x04K\x01\x86\x89ccollections\nOrderedDict\n)RtR"
    )
    return string(name) + desc


def release(p, data, idx=None):
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(
            "net/data.pkl",
            idx
            or b"\x80\x02}("
            + b"".join(dense(name, str(i)) for i, name in enumerate(data))
            + b"u.",
        )
        z.writestr("net/version", b"3\n")
        z.writestr("net/byteorder", b"little")
        for i, value in enumerate(data.values()):
            z.writestr(f"net/data/{i}", value.astype("<f4").tobytes())


class Archive(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.file = self.d / "fold.bin"
        self.x = np.arange(8, dtype="<f4").reshape(2, 4)
        release(self.file, {"a": self.x, "b": self.x * 2})

    def change(self, k="a"):
        return {"edits": [{"op": "add", "target": k, "slice": [0, 1], "value": 0.125}]}

    def test_no_torch_direct_and_multiple_revisions(self):
        with self.assertRaisesRegex(ValueError, "trusted"):
            open_model(self.file)
        j = Project(self.file, self.d / "h", trusted=True)
        self.assertTrue(j.model.direct)
        np.testing.assert_array_equal(j.read("b"), self.x * 2)
        first = j.stage(self.change())
        second = j.stage(self.change("b"), parent=first)
        result = self.d / "baked"
        j.bake(second, result, weights_only=True)
        with self.assertRaisesRegex(ValueError, "trusted"):
            verify_bake(result)
        _, m = verify_bake(result, trusted=True)
        with zipfile.ZipFile(m.path) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(np.frombuffer(z.read("net/data/1"), "<f4")[1], 2.125)
        self.file.unlink()
        undo(result, j.root, self.d / "earlier", trusted=True, to=first)
        prior = open_model(self.d / "earlier/model" / self.file.name, trusted=True)
        self.assertEqual(prior.read("a")[0, 1], 1.125)
        self.assertEqual(prior.read("b")[0, 1], 2.0)
        self.assertTrue(
            undo(result, j.root, self.d / "old", trusted=True)["exact_files"]
        )

    def test_crc_all_members_checked_including_unchanged(self):
        source = self.file.read_bytes()
        off = open_model(self.file, trusted=True).slots["b"].offset
        damaged = bytearray(source)
        damaged[off + 11] ^= 8
        self.file.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            Project(self.file, self.d / "h", trusted=True)
        self.assertFalse((self.d / "h").exists())
        self.file.write_bytes(source)
        with (
            patch("workshop_core.progress._PARALLEL", 1),
            patch("workshop_core.progress._CHUNK", 7),
        ):
            j = Project(self.file, self.d / "h", trusted=True)
            self.file.write_bytes(damaged)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                j.stage(self.change())
            self.assertEqual(j.ledger.list(), [])

    def test_inert_state_descriptors_and_bounds(self):
        data = b"\x80\x02}(" + dense("a", "0") + b"u."
        for buf in [
            b"",
            data[:-1],
            data + b".",
            data.replace(b"FloatStorage", b"OtherStorage"),
            data.replace(b"_rebuild_tensor_v2", b"load"),
            b"\x80\x02cbuiltins\nprint\n)R.",
            b"\x80\x02}(X\x01\x00\x00\x00aK\x01u.",
            b"\x80\x02}(" + dense("a", "0") * 2 + b"u.",
            data.replace(b"cpuK\x08", b"cpuK\x03"),
        ]:
            with self.assertRaises(ValueError):
                state_index(buf)
        release(self.file, {"a": self.x}, idx=data.replace(b"cpuK\x08", b"cpuK\x09"))
        with self.assertRaisesRegex(ValueError, "storage|record"):
            open_model(self.file, trusted=True)
        with zipfile.ZipFile(self.file, "w") as z:
            z.writestr("source/data.pkl", data)
        with self.assertRaises(ValueError):
            open_model(self.file, trusted=True)

    def test_shard_directory_and_tied_mirrors(self):
        root = self.d / "weights"
        root.mkdir()
        m = {"embed_tokens.weight": "a.bin", "lm_head.weight": "b.bin", "a": "a.bin"}
        release(root / "a.bin", {k: self.x for k, v in m.items() if v == "a.bin"})
        release(root / "b.bin", {"lm_head.weight": self.x})
        index = root / "pytorch_model.bin.index.json"
        index.write_text(json.dumps({"weight_map": m}))
        (root / "config.json").write_text('{"tie_word_embeddings":true}')
        with self.assertRaises(ValueError):
            open_model(root)
        j = Project(root, self.d / "h", trusted=True)
        for key in ("embed_tokens.weight", "lm_head.weight"):
            self.assertFalse(j.model.slots[key].editable)
            with self.assertRaises(ValueError):
                j.stage(self.change(key))
        r = j.stage(self.change())
        j.bake(r, self.d / "baked", weights_only=True)
        self.assertTrue(
            undo(self.d / "baked", j.root, self.d / "undo", trusted=True)["exact_files"]
        )
        index.write_text(json.dumps({"weight_map": dict(m, a="b.bin")}))
        with self.assertRaisesRegex(ValueError, "mapping"):
            open_model(root, trusted=True)
        index.write_text(json.dumps({"weight_map": dict(m, a="../a.bin")}))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            open_model(root, trusted=True)
        index.write_text(json.dumps({"weight_map": dict(m, a="gone.bin")}))
        with self.assertRaisesRegex(ValueError, "Shards"):
            open_model(root, trusted=True)

    @skipUnless(find_spec("torch"), "PyTorch native serialization")
    def test_native_metadata_aliases_and_aligned_views(self):
        import torch

        for protocol in (2, 3, 4, 5):
            d = self.d / str(protocol)
            d.mkdir()
            path = d / "state.pt"
            v = torch.arange(50, dtype=torch.float32)
            net = torch.nn.Linear(4, 2)
            state = net.state_dict()
            state["parameter"] = torch.nn.Parameter(torch.ones(2, 4))
            state["a"] = v[6:14].view(2, 4)
            state["b"] = torch.randn(8).to(torch.bfloat16)
            state["view"] = torch.arange(6).reshape(3, 2).t()
            state["shared"] = torch.ones(54)
            state["same"] = state["shared"]
            state["mask"] = torch.tensor(1)
            state["empty"] = torch.empty(0)
            torch.save(state, path, pickle_protocol=protocol)
            j = Project(path, d / "h", trusted=True)
            self.assertTrue(j.model.direct)
            self.assertEqual(j.model.info["aliases"], [["same", "shared"]])
            self.assertFalse(j.model.slots["view"].editable)
            self.assertEqual(j.model.raw("view"), state["view"].numpy().tobytes())
            self.assertEqual(
                j.model.raw("parameter"), state["parameter"].detach().numpy().tobytes()
            )
            self.assertEqual(j.window("a", [0, 0], 3)["rows"][1]["value"], 7.0)
            r = j.stage(self.change())
            j.bake(r, d / "baked", weights_only=True)
            _, model = verify_bake(d / "baked", trusted=True)
            with zipfile.ZipFile(model.path) as z:
                self.assertIsNone(z.testzip())
            # Use the default tensor-only loader for the default protocol.
            if protocol == 2:
                result = torch.load(model.path, weights_only=True, map_location="cpu")
                self.assertEqual(result["a"][0, 1].item(), 7.125)
                self.assertEqual(result._metadata, state._metadata)
                self.assertEqual(result["a"].storage_offset(), 6)
                self.assertEqual(result["shared"].data_ptr(), result["same"].data_ptr())
                torch.testing.assert_close(result["view"], state["view"])
            self.assertTrue(
                undo(d / "baked", j.root, d / "recovered", trusted=True)["exact_files"]
            )
