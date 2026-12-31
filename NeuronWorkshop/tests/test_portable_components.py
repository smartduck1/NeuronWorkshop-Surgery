"""Portable component composition with real file readers and explicit names."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import Project, Resident, open_model
from workshop_core.history import undo, verify_bake
from workshop_core.studio import Studio


def safe(path, tensors):
    fields = {}
    data = b""
    for name, value in tensors.items():
        start = len(data)
        data += value.astype("<f4").tobytes()
        fields[name] = dict(
            dtype="F32", shape=list(value.shape), data_offsets=[start, len(data)]
        )
    body = json.dumps(fields).encode()
    path.write_bytes(struct.pack("<Q", len(body)) + body + data)


def delta(name, value):
    return dict(op="add", target=name, slice=[1, 2], value=value)


class Groups(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.src = d = self.d / "src"
        d.mkdir()
        self.a = np.arange(32, dtype="<f4").reshape(4, 8)
        self.b = self.a[::-1].copy()
        self.alias = d / "example.wspack.json"

    def member(self, parts, sidecars=None):
        body = {"format": "workshop.pack.v1", "components": parts}
        if sidecars is not None:
            body["sidecars"] = sidecars
        self.alias.write_text(json.dumps(body), encoding="utf8")

    def setup_mixed(self):
        d = self.src
        np.save(d / "signal.npy", self.a)
        np.savez_compressed(d / "image.npz", x=self.b)
        np.savez_compressed(d / "spare.npz", x=self.b)
        (d / "instructions.txt").write_text("RGB in original order.")
        (d / "encoder").mkdir()
        safe(d / "encoder/weights.safetensors", dict(x=self.a, buf=self.b))
        self.member(
            dict(
                sound="signal.npy",
                vision="image.npz",
                latent="encoder",
                spare="spare.npz",
            ),
            ["instructions.txt"],
        )

    def pipeline(self):
        p = self.src
        index = {"_class_name": "DemoPipeline"}
        for tag, a in (("unet", self.a), ("vae", self.b)):
            index[tag] = ["diffusers", "Example"]
            folder = p / tag
            folder.mkdir()
            (folder / "config.json").write_text("{}")
            names = {
                "layer.weight": "main.safetensors",
                "other.weight": "rest.safetensors",
            }
            for name, file in names.items():
                safe(folder / file, {name: a})
            (folder / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": names})
            )
        index["scheduler"] = ["diffusers", "Schedule"]
        index["optional"] = [None, None]
        (p / "scheduler").mkdir()
        (p / "scheduler/scheduler_config.json").write_text('{"timesteps":12}')
        (p / "model_index.json").write_text(json.dumps(index))
        return p

    def test_mixed_virtual_and_direct(self):
        self.setup_mixed()
        j = Project(self.alias, self.d / "h")
        self.assertEqual(
            set(j.model.slots),
            {"vision::x", "sound::array", "latent::x", "latent::buf", "spare::x"},
        )
        self.assertFalse(j.model.direct)
        self.assertEqual(j.window("latent::x", [1, 2], 1)["rows"][0]["value"], 10.0)
        jobs = [
            delta("vision::x", 0.375),
            delta("sound::array", 0.25),
            delta("latent::x", 0.125),
        ]
        with patch("workshop_core.streaming.ELEMENTS", 10):
            r = j.stage({"edits": jobs})
        base = Resident(j).view()
        for change in jobs:
            name = change["target"]
            x = base[name].copy()
            x[1, 2] += change["value"]
            np.testing.assert_array_equal(j.read(name, r), x)
        j.bake(r, self.d / "out", weights_only=True)
        _, b = verify_bake(self.d / "out")
        self.assertEqual(
            b.files["spare.npz"].read_bytes(), (self.src / "spare.npz").read_bytes()
        )
        for name in b.slots:
            np.testing.assert_array_equal(j.read(name, r), b.read(name))
        with np.load(b.files["image.npz"]) as image:
            np.testing.assert_array_equal(image["x"], j.read("vision::x", r))
        undo(self.d / "out", j.root, self.d / "undo")
        m = open_model(self.d / "undo/model" / self.alias.name)
        for name in m.slots:
            np.testing.assert_array_equal(m.read(name), j.read(name))

    def test_pipeline_independent_indices_and_protected_metadata(self):
        p = self.pipeline()
        j = Project(p, self.d / "hist")
        self.assertEqual(j.model.format, "model-pipeline")
        self.assertEqual(j.model.info["components"]["vae"]["tensors"], 2)
        first = j.stage({"edits": [delta("unet::layer.weight", 1.5)]})
        second = j.stage({"edits": [delta("vae::layer.weight", 0.25)]}, parent=first)
        j.bake(second, self.d / "final", weights_only=True)
        _, m = verify_bake(self.d / "final")
        self.assertTrue(m.direct)
        self.assertEqual(m.read("unet::layer.weight")[1, 2], 11.5)
        self.assertEqual(m.read("vae::layer.weight")[1, 2], 18.25)
        unchanged = set(m.files) - {"unet/main.safetensors", "vae/main.safetensors"}
        self.assertEqual(len(unchanged), 8)
        for name in unchanged:
            self.assertEqual((p / name).read_bytes(), m.files[name].read_bytes())
        self.assertTrue(undo(self.d / "final", j.root, self.d / "undo")["exact_files"])
        (m.path / "scheduler/scheduler_config.json").write_text('{"timesteps":11}')
        with self.assertRaises(ValueError):
            j.model.verify_copy(open_model(m.path), j.overlay(second))
        with self.assertRaises(ValueError):
            verify_bake(self.d / "final")

    def test_pipeline_rejects_extra_code_or_undeclared_model(self):
        p = self.pipeline()
        (p / "vae/run.py").write_text("pass")
        with self.assertRaises(ValueError):
            open_model(p)
        (p / "vae/run.py").unlink()
        (p / "vae").rename(p / "other")
        with self.assertRaisesRegex(ValueError, "absent"):
            open_model(p)

    def test_fragmented_members_preserve_offsets(self):
        p = self.src
        (p / "left.t").write_bytes(b"xyz" + self.a.tobytes()[:11])
        (p / "right.t").write_bytes(self.a.tobytes()[11:] + b"end")
        parts = [
            dict(file="left.t", offset=3, size=11),
            dict(file="right.t", offset=0, size=self.a.nbytes - 11),
        ]
        (p / "mapped.wsp.json").write_text(
            json.dumps(
                dict(
                    format="workshop.binary.v2",
                    tensors={"W": {"shape": [4, 8], "dtype": "F32", "parts": parts}},
                )
            )
        )
        self.member({"test": "mapped.wsp.json"})
        j = Project(self.alias, self.d / "h")
        self.assertEqual(j.window("test::W", 2, 2)["source_bytes"], 8)
        r = j.stage(
            {"edits": [dict(op="set", target="test::W", slice=[0, 2], value=-1.2345)]}
        )
        j.bake(r, self.d / "baked", weights_only=True)
        _, m = verify_bake(self.d / "baked")
        self.assertAlmostEqual(float(m.read("test::W")[0, 2]), -1.2345, places=5)
        self.assertEqual(m.files["left.t"].read_bytes()[:3], b"xyz")
        self.assertTrue(undo(self.d / "baked", j.root, self.d / "old")["exact_files"])

    def test_no_ambiguous_pack(self):
        self.setup_mixed()
        for parts, side in [
            ({"empty": "example.wspack.json"}, []),
            ({"bad::alias": "signal.npy"}, []),
            ({"x": "signal.npy", "X": "spare.npz"}, []),
            ({"x": "signal.npy", "y": "signal.npy"}, []),
            ({"x": "encoder/weights.safetensors", "y": "encoder"}, []),
            ({"x": "../signal.npy"}, []),
            ({"x": "signal.npy"}, ["example.wspack.json"]),
            ({"x": "signal.npy"}, ["instructions.txt", "instructions.txt"]),
            ({"x": "signal.npy"}, ["unsafe.py"]),
        ]:
            self.member(parts, side)
            with self.assertRaises(ValueError):
                open_model(self.alias)
        self.member({"alpha": "signal.npy"})
        self.assertEqual(
            set(open_model(self.alias).files), {"signal.npy", self.alias.name}
        )

    def test_studio_folder_cache_invalidated_on_new_asset(self):
        self.pipeline()
        s = Studio(self.d / "ui", inputs=self.src)
        s.run(dict(action="create", project="Set", model=".", kind="tensor"))
        info = s.run(dict(action="open", project="Set"))
        self.assertEqual(info["model"]["items"][0]["component"], "unet")
        (self.src / "vae/tokenizer.json").write_text("{}")
        with self.assertRaises(ValueError):
            s.run(dict(action="open", project="Set"))
