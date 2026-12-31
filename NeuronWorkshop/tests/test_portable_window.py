"""Untrusted interval previews, independent full integrity checks and edit persistence."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import Project, Resident, Workbench, open_model
from workshop_core.formats import Npy
from workshop_core.studio import Studio
from workshop_core.window import read, sample


class Window(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.x = np.random.default_rng(882).normal(size=(1025, 301)).astype("f")
        self.base = self.d / "w.npy"
        np.save(self.base, self.x)
        self.j = Project(self.base, self.d / "h")

    def change(self):
        return {
            "edits": [
                {
                    "target": "array",
                    "op": "scatter",
                    "indices": [[0, 0], [376, 0], [1024, 300]],
                    "value": [1.0, 2.0, 3.0],
                }
            ]
        }

    def chain(self):
        r = self.j.stage(self.change())
        s = self.j.stage(
            {"edits": [{"target": "array", "op": "scale", "scale": 0.5}]}, parent=r
        )
        return r, s

    def test_nested_branches_dense_and_sparse(self):
        j = self.j
        r, s = self.chain()
        session = Resident(j)
        bench = Workbench(j, s)
        expected = self.x.copy()
        expected[[0, 376, 1024], [0, 0, 300]] += [1.0, 2.0, 3.0]
        np.testing.assert_array_equal(j.read("array", r), expected)
        np.testing.assert_array_equal(j.read("array", s), expected * 0.5)
        with (
            patch.object(
                j.model, "raw", side_effect=AssertionError("Unexpected whole file read")
            ),
            patch.object(
                j.model, "blocks", side_effect=AssertionError("Unexpected scan")
            ),
        ):
            for start in (0, 376 * 301 - 7, 262140, self.x.size - 1):
                i = list(map(int, divmod(start, 301)))
                a = sample(j, "array", i, 14, revision=s, against=r)
                self.assertEqual(a["patches"], {"sparse": 2, "streamed": 1})
                before = expected.ravel()[start : start + 14]
                self.assertEqual(a["source_bytes"], before.nbytes)
                self.assertEqual(a["changed"], len(before))
                self.assertEqual(a["rows"][0]["index"], i)
                np.testing.assert_array_equal([z["before"] for z in a["rows"]], before)
                np.testing.assert_array_equal(
                    [z["value"] for z in a["rows"]], before * 0.5
                )
                np.testing.assert_array_equal(
                    bench.window("array", start, 14), before * 0.5
                )
                np.testing.assert_array_equal(
                    session.view(r).window("array", i, 14), before
                )
                np.testing.assert_array_equal(
                    session.view().window("array", i, 14),
                    self.x.ravel()[start : start + 14],
                )
        value = read(j, "array", 0, 1, revision=s)
        value.fill(123.0)
        self.assertEqual(read(j, "array", 0, 1, revision=s)[0], expected[0, 0] * 0.5)

    def test_bad_metadata_source_and_limits(self):
        j = self.j
        for i in (
            [5],
            [3, 2, 1],
            None,
            1.5,
            -1,
            [0, -1],
            [1025, 0],
            [0, 301],
            True,
            self.x.size,
        ):
            with self.assertRaises(ValueError):
                j.window("array", i)
        for n in (False, -1, 0, 1.7, 2**40):
            with self.assertRaises(ValueError):
                j.window("array", count=n, max_bytes=64)
        with self.assertRaises(ValueError):
            sample(j.model, "array", revision="unknown")
        with self.assertRaises(ValueError):
            j.window("array", against="unknown")
        with self.assertRaises(ValueError):
            read(j, "invalid")
        before = j.source_stamp
        np.save(self.base, self.x[1:].copy())
        with self.assertRaisesRegex(ValueError, "changed"):
            j.window("array")
        self.assertEqual(before, j.source_stamp)

    def test_corruption_outside_selection_does_not_go_unnoticed(self):
        r, s = self.chain()
        for rev in r, s:
            p = self.j.ledger.payload(rev, 0)
            data = p.read_bytes()
            for bad in [data[:-1], data + b"x", data[:-1] + bytes([data[-1] ^ 8])]:
                p.write_bytes(bad)
                with self.assertRaises(ValueError):
                    self.j.window("array", 130, 1, revision=s)
            p.write_bytes(data)

    def test_crossing_a_float_split_over_files(self):
        a = self.x[:12, :13].copy()
        raw = a.tobytes()
        p = self.d / "example.wsp.json"
        parts = []
        for i, (left, right) in enumerate(
            [(0, 13), (13, 15), (15, 35), (35, len(raw))]
        ):
            filename = f"weights-{i}.bin"
            (self.d / filename).write_bytes(b"!" * i + raw[left:right] + b"end")
            parts.append(dict(file=filename, offset=i, size=right - left))
        p.write_text(
            json.dumps(
                {
                    "format": "workshop.binary.v2",
                    "tensors": {
                        "w": {"shape": [12, 13], "dtype": "F32", "parts": parts}
                    },
                }
            )
        )
        m = open_model(p)
        np.testing.assert_array_equal(read(m, "w", [0, 3], 7), a.flat[3:10])
        self.assertEqual(sample(m, "w", [0, 3], 7)["source_bytes"], 28)

    def test_member_budget_and_scalar(self):
        p = self.d / "a.npz"
        np.savez_compressed(p, data=self.x, scalar=np.array(42.0))
        m = open_model(p)
        with patch.object(m, "raw", side_effect=AssertionError("Read over budget")):
            with self.assertRaisesRegex(ValueError, "large member"):
                read(m, "data", 0, 2, max_bytes=4096)
        a = sample(m, "data", 301, 3)
        self.assertEqual((a["source_bytes"], a["access"]), (self.x.nbytes, "container"))
        self.assertEqual(a["rows"][1]["index"], [1, 1])
        self.assertEqual(sample(m, "scalar", [], 1)["rows"][0]["value"], 42.0)
        self.assertEqual(sample(m, "scalar")["rows"][0]["index"], [])

    def test_studio_bounded_preview_and_separate_proof_of_base(self):
        studio = Studio(self.d / "ui")
        model = studio.inputs / "weights.npy"
        np.save(model, self.x)

        def run(action, **kw):
            return studio.run(dict(project="First", action=action, **kw))

        seen = []
        real = Npy.snapshot

        def snap(model):
            seen.append(model.path)
            return real(model)

        with patch.object(Npy, "snapshot", snap):
            run("create", kind="tensor", model=model.name)
            first = run("open")
            self.assertEqual(first["model"]["tensors"], 1)
            for k in (0, 4, 1000, 1001):
                result = run("window", tensor="array", index=k)
                self.assertEqual(result["source_bytes"], 128)
            with self.assertRaises(ValueError):
                run("window", tensor="array", count=2049)
            self.assertEqual(len(seen), 1)
            r = run("stage", plan=self.change())["revision"]
            self.assertEqual(len(seen), 2)
            result = run("window", tensor="array", index=[376, 0], revision=r)
            self.assertEqual(result["changed"], 1)
            self.assertEqual(len(seen), 2)
            studio._open("First")
            self.assertEqual(len(seen), 3)
            # A matching timestamp is only a preview hint. The independent content check must still reject this.
            from workshop_core.resident import _stamp

            stamp = _stamp(studio._recent[0].model)
            np.save(model, self.x * 2)
            with patch("workshop_core.resident._stamp", return_value=stamp):
                with self.assertRaisesRegex(ValueError, "changed"):
                    run("stage", plan=self.change())
                with self.assertRaisesRegex(ValueError, "endpoint differs"):
                    run("stage", plan=self.change(), revision=r)
            with self.assertRaises(ValueError):
                run("window", tensor="array")
            self.assertEqual(len(run("recovery")["history"]), 1)
