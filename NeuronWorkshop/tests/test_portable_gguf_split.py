"""Header, addressing, block preservation and independent GGUF readers."""

from __future__ import annotations

import struct
import tempfile
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from workshop_core import Project
from workshop_core import kquant as k
from workshop_core.formats import open_model
from workshop_core.gguf_grids import FROZEN, Grid
from workshop_core.gguf_io import DIMS, read_directory
from workshop_core.history import undo, verify_bake
from workshop_core.window import sample


def pack(t, *xs):
    return struct.pack("<" + t, *xs)


def txt(s):
    b = s.encode()
    return pack("Q", len(b)) + b


def shard(tensors, parts=None, *, arch="example", version=3, extra=b"", alignment=32):
    fields = [
        txt("general.architecture") + pack("I", 8) + txt(arch),
        txt("general.alignment") + pack("II", 4, alignment),
        txt("other") + pack("IIQ", 9, 8, 3) + txt("私") + txt("") + txt("x" * 5003),
    ]
    if parts is not None:
        for name, num in zip(("no", "count", "tensors.count"), parts):
            fields.append(
                txt("split." + name)
                + (pack("Ii", 5, num) if name.startswith("t") else pack("IH", 2, num))
            )
    if extra:
        fields.append(extra)
    header = (
        b"GGUF" + pack("IQQ", version, len(tensors), len(fields)) + b"".join(fields)
    )
    body = b""
    for name, kind, shape, raw in tensors:
        body += b"\0" * ((-len(body)) % alignment)
        header += (
            txt(name)
            + pack("I", len(shape))
            + pack("Q" * len(shape), *reversed(shape))
            + pack("IQ", kind, len(body))
        )
        body += raw
    return header + b"\0" * ((-len(header)) % alignment) + body


class GGUF(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.a, self.b = (self.d / f"network-{n:05d}-of-00002.gguf" for n in (1, 2))
        self.one = (
            "layers.α.weight",
            41,
            (2, 128),
            (pack("e", 1.5) + b"\x55" * 16) * 2,
        )
        self.two = ("head", 42, (4, 64), (pack("e", 0.25) + b"\xe4" * 16) * 4)
        self.w = ("bias", 0, (3,), pack("fff", 0.5, 1.0, 0.0))
        self.a.write_bytes(shard([self.one], (0, 2, 3), alignment=64))
        self.b.write_bytes(shard([self.w, self.two], (1, 2, 3)))

    def test_storage_recovery_and_last_partial_window(self):
        j = Project(self.a, self.d / "changes")
        self.assertEqual(j.model.format, "gguf-split")
        self.assertEqual(j.model.info["parts"][1]["tensors"], 2)
        name = self.one[0]
        np.testing.assert_array_equal(j.read(name).ravel(), np.tile([1.5, -1.5], 128))
        np.testing.assert_array_equal(
            j.read("head").ravel(), np.tile([-0.25, 0, 0.25, 0.5], 64)
        )
        old = [x.read_bytes() for x in (self.a, self.b)]
        changes = [
            {"op": "set", "target": name, "slice": [1, 127], "value": 1.7},
            {"op": "set", "target": "head", "slice": [2, 0], "value": 0.26},
            {"op": "add", "target": "bias", "slice": [2], "value": 3.0},
        ]
        with patch("workshop_core.streaming.ELEMENTS", 48):
            r = j.stage({"edits": changes})
        expected = j.read("head").copy()
        expected[2, 0] = 0.25
        np.testing.assert_array_equal(j.read("head", r), expected)
        with patch.object(
            j.model, "raw", side_effect=AssertionError("Unexpected full read")
        ):
            x = j.window("head", [1, 62], 4, revision=r)
            self.assertEqual(x["source_bytes"], 36)
            self.assertEqual((x["start"], x["count"], x["changed"]), (126, 4, 1))
            self.assertEqual(
                x["rows"][2],
                {"index": [2, 0], "before": -0.25, "value": 0.25, "delta": 0.5},
            )
            self.assertEqual(
                j.window(name, 255, 20, revision=r)["rows"][0]["value"], 1.5
            )
        j.bake(r, self.d / "packed", weights_only=True)
        _, b = verify_bake(self.d / "packed")
        for n in j.model.slots:
            np.testing.assert_array_equal(b.read(n), j.read(n, r))
        self.assertEqual([x.read_bytes() for x in (self.a, self.b)], old)
        self.assertEqual(
            [
                sum(a != z for a, z in zip(b.files[x.name].read_bytes(), o))
                for x, o in zip((self.a, self.b), old)
            ],
            [1, 3],
        )
        self.a.unlink()
        self.b.unlink()
        self.assertTrue(
            undo(self.d / "packed", j.root, self.d / "recovered")["exact_files"]
        )
        self.assertEqual(
            [
                next((self.d / "recovered").rglob(x.name)).read_bytes()
                for x in (self.a, self.b)
            ],
            old,
        )

    def test_metadata_only_first_and_gguf_v2(self):
        self.a.write_bytes(shard([], (0, 2, 2), version=2))
        self.b.write_bytes(shard([self.one, self.two], (1, 2, 2), version=2))
        m = open_model(self.a)
        self.assertEqual(m.info["version"], 2)
        self.assertEqual(m.info["parts"][0]["tensors"], 0)
        self.assertEqual(sample(m, "head", 127, 2)["source_bytes"], 36)
        p = self.d / "some.gguf"
        p.write_bytes(shard([self.w]))
        self.assertEqual(open_model(p).format, "gguf")
        self.assertEqual(read_directory(p)[1], [("bias", (3,), "F32", 0, 12)])

    def test_inconsistent_shards_rejected(self):
        with self.assertRaisesRegex(ValueError, "first GGUF"):
            open_model(self.b)
        for invalid in (
            shard([self.w, self.two], (0, 2, 3)),
            shard([self.w, self.two], (1, 2, 4)),
            shard([self.w, self.two], (1, 2, 3), arch="other"),
            shard([self.w, self.two], (1, 2, 3), version=2),
            shard([self.one, self.two], (1, 2, 3)),
            shard([self.w, self.two], (1, 2, 3))[:-1],
            shard([self.w], (1, 2, 3)),
            shard([], (1, 2, 3)),
            shard([self.w, self.two], (1, 2)),
            shard([self.w, self.two]),
            b"",
        ):
            self.b.write_bytes(invalid)
            with self.assertRaises(ValueError):
                open_model(self.a)
        self.b.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            open_model(self.a)
        self.a.rename(self.d / "wrong.gguf")
        with self.assertRaisesRegex(ValueError, "filename"):
            open_model(self.d / "wrong.gguf")

    def test_bad_header_and_zero_scale(self):
        p = self.d / "m.gguf"
        for bad in (
            shard([self.one], version=4),
            shard([self.one], alignment=24),
            shard([("x", 42, (60,), b"\0" * 18)]),
            shard([("x", 173, (128,), b"")]),
            shard([self.one], extra=txt("general.alignment") + pack("II", 4, 32)),
            shard([self.w], extra=txt("array") + pack("IIQ", 9, 8, 1 << 62)),
            shard([self.w], extra=txt("huge") + pack("IQ", 8, 1 << 62)),
            b"GGUF" + pack("IQQ", 3, 2**31, 1),
        ):
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                open_model(p)
        p.write_bytes(
            shard(
                [
                    ("flat", 20, (32,), b"\0\0" + b"\x35" * 16),
                    ("read_only", 17, (256,), b"\0" * 74),
                ]
            )
        )
        j = Project(p, self.d / "hist")
        self.assertFalse(j.model.slot("read_only", edit=False).editable)
        s = j.model.slot("flat")
        self.assertEqual(
            s.encode(np.ones(32), j.model.raw("flat")), j.model.raw("flat")
        )
        self.assertEqual(s.round_point([0], [1.5])[0], 0.0)
        with self.assertRaises(ValueError):
            j.stage(
                {"edits": [{"op": "add", "target": "flat", "slice": [0], "value": 5.0}]}
            )
        self.assertFalse(j.ledger.list())

    def test_q8_k_dependent_group_sums(self):
        x = np.arange(-128, 128, dtype="i1")
        s = x.reshape(16, 16).sum(1, dtype="<i2")
        raw = pack("f", 0.25) + x.tobytes() + s.tobytes()
        g = Grid("q", (256,), "Q8_K", "q", 0, 292)
        v = g.decode(raw)
        v[18] = 1000
        out = g.encode(v, raw)
        x[18] = 127
        self.assertEqual(out[:260], raw[:4] + x.tobytes())
        self.assertEqual(out[260:], x.reshape(16, 16).sum(1, dtype="<i2").tobytes())

    def test_fixed_scale_grids_isolation_and_scalar_predictions(self):
        rng = np.random.default_rng(844)
        for kind in FROZEN:
            with self.subTest(kind=kind):
                n, b = DIMS[kind]
                a = blocks(kind, 19, rng)
                raw = a.tobytes()
                self.a.write_bytes(raw)
                slot = Grid("t", (len(a), n), kind, "a", 0, a.size, source=self.a)
                y = slot.decode(raw)
                self.assertEqual(slot.encode(y, raw), raw)
                trial = y.copy()
                trial[:, 12] = -trial[:, 12]
                expected = slot.decode(slot.encode(trial, raw))
                np.testing.assert_array_equal(expected[trial == y], y[trial == y])
                for i in range(19):
                    self.assertEqual(
                        slot.round_point((i, 12), trial[i, 12:13])[0], expected[i, 12]
                    )

    @skipUnless(find_spec("gguf"), "Optional independent GGUF reader")
    def test_third_party_split(self):
        import gguf as g

        x = self.d / "ref.gguf"
        writer = g.GGUFWriter(x, "trial", split_max_tensors=2, small_first_shard=True)
        expected = {}
        for i in range(5):
            a = np.arange(32, dtype="f").reshape(2, 16) + i
            expected["p" + str(i)] = a
            writer.add_tensor("p" + str(i), a)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        first = sorted(self.d.glob("ref-*.gguf"))[0]
        j = Project(first, self.d / "p")
        self.assertEqual(len(j.model.files), 4)
        edits = []
        for i in [0, 2, 4]:
            name = "p" + str(i)
            expected[name][1, 3] += 0.5
            edits.append({"op": "add", "target": name, "value": 0.5, "slice": [1, 3]})
        r = j.stage({"edits": edits})
        j.bake(r, self.d / "native", weights_only=True)
        _, m = verify_bake(self.d / "native")
        actual = {
            t.name: t.data.copy()
            for f in m.files.values()
            for t in g.GGUFReader(f).tensors
        }
        self.assertEqual(set(actual), set(expected))
        for n in actual:
            np.testing.assert_array_equal(actual[n], expected[n])
        self.assertTrue(undo(self.d / "native", j.root, self.d / "undo")["exact_files"])

    @skipUnless(find_spec("gguf"), "Optional independent GGUF codecs")
    def test_reference_reader(self):
        import gguf as g

        rng = np.random.default_rng(36276)
        small = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"]
        for kind in [*small, *k.KQUANTS, *FROZEN]:
            if kind in ("Q1_0", "Q2_0", "Q8_K"):
                continue
            with self.subTest(kind=kind):
                n, b = DIMS[kind]
                a = blocks(kind, 271, rng)
                if kind in FROZEN:
                    y = Grid("t", (len(a), n), kind, "a", 0, a.size).decode(a.tobytes())
                else:
                    y = k.decode(kind, a)
                t = g.GGMLQuantizationType[kind]
                if kind in small:
                    trial = rng.normal(size=(1025, n)).astype("f")
                    np.testing.assert_array_equal(
                        k._fresh(kind, trial), g.quantize(trial, t)
                    )
                np.testing.assert_array_equal(y, g.dequantize(a, t))


def blocks(kind, count, rng):
    _, b = DIMS[kind]
    a = rng.integers(0, 256, (count, b), dtype="u1")
    if kind == "Q2_K":
        a[:, [81, 83]] = 47
    elif kind in ["Q4_K", "Q5_K", "Q4_1", "Q5_1"]:
        a[:, [1, 3]] = 51
    elif kind in ["Q6_K", "Q3_K", "TQ1_0", "TQ2_0"]:
        a[:, -1] = 46
    elif kind == "MXFP4":
        a[:, 0] = 126
    elif kind == "NVFP4":
        a[:, :4] &= 127
    elif kind == "Q8_K":
        a[:, :4] = np.array([0.1], dtype="f").view("u1")
    else:
        a[:, 1] = 55
    return a
