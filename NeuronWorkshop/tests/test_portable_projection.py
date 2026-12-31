"""Check forecasts against production encoding, actual staged revisions and native containers."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from workshop_core import Project, open_model, projection
from workshop_core.gguf_io import TYPES
from workshop_core.model import QUANT
from workshop_core.path_sweep import screen
from wsp_tools.wsp_live_surgery import LiveChain


def row(name, y, x, movement):
    return dict(target=name, index=[y, x], delta=movement)


class Storage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)

    def test_mixed_half_and_overflow(self):
        np.save(self.p / "W.npy", np.eye(3, dtype="f2"))
        j = Project(self.p / "W.npy", self.p / "H")
        plan = dict(
            scales=[0, 0.0001, 1.0, 1.0001, -0.5, 1e28, 1e60],
            direction=[row("array", 0, 0, 0.5)],
        )
        result = LiveChain.forecast(j, plan)
        self.assertEqual(result["distinct"], 2)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["rejected"], 2)
        self.assertEqual(result["unchanged"], 2)
        self.assertEqual(result["rows"][1]["erased"], 1)
        self.assertEqual(result["rows"][3]["representative"], 2)
        self.assertEqual(result["columns"][0]["smallest_tested_move"], -0.5)
        self.assertEqual(len(j.ledger.list()), 0)
        json.dumps(result, allow_nan=False)
        for ix in [0, 1, 5, 6]:
            with self.assertRaises(ValueError):
                projection.stage(j, plan, ix)
        self.assertEqual(len(j.ledger.list()), 0)
        r = LiveChain.stage_forecast(j, plan, 3)
        self.assertEqual(j.read("array", r["staged"])[0, 0], 1.5)
        metrics = j.ledger.read(r["staged"])["changes"][0]["metrics"]
        self.assertGreater(metrics["max_rounding"], 0)
        self.assertEqual(metrics["collateral"], 0)
        with self.assertRaisesRegex(ValueError, "max_rounding"):
            projection.stage(j, plan, 3, limits=dict(max_rounding=0))
        x = projection.forecast(j, plan, revision=r["staged"], detail=0)
        self.assertEqual(x["columns"][0]["before"], 1.5)
        self.assertNotIn("stored", x["rows"][2])

    def test_gguf_writer_and_parent_storage(self):
        from test_portable_gguf_split import blocks, shard

        rng = np.random.default_rng(188812899)
        ts = []
        for number, (kind, n, _width) in TYPES.items():
            if kind not in QUANT:
                continue
            ts.append((kind, number, (2, n), blocks(kind, 2, rng).tobytes()))
        path = self.p / "source.gguf"
        path.write_bytes(shard(ts))
        j = Project(path, self.p / "history")
        for name in QUANT:
            with self.subTest(code=name):
                x = j.read(name)
                base = float(np.max(np.abs(x)))
                plan = dict(
                    scales=[0.01, 0.1, 0.5, 1.0, 2.0, -1.0, -10.0, 10.0],
                    direction=[
                        row(name, 0, 0, base),
                        row(name, 0, 1, -base),
                        row(name, 0, 12, -base * 0.31),
                    ],
                )
                projected = projection.calculate(j, **plan)
                self.assertEqual(projected.shared, 1)
                self.assertEqual(projected.errors, {})
                slot = j.model.slot(name)
                for i, _strength in enumerate(plan["scales"]):
                    requested = x.copy()
                    requested[0, [0, 1, 12]] = projected.desired[i]
                    # Whole matrix encoder as an independent path to the same bytes.
                    encoded = slot.encode(requested, j.model.raw(name), protect=True)
                    got = slot.decode(encoded)
                    np.testing.assert_array_equal(
                        got[0, [0, 1, 12]], projected.stored[i]
                    )
                if all(g == -1 for g in projected.groups()):
                    # This independent random fixture has an actual zero group scale.
                    self.assertEqual(name, "Q3_K")
                    self.assertTrue(np.all(x[0, :16] == 0))
                    self.assertEqual(
                        projected.summary()["unchanged"], len(plan["scales"])
                    )
                    with self.assertRaisesRegex(ValueError, "No numerical change"):
                        projection.stage(j, plan, 1)
                    plan = dict(
                        plan, direction=plan["direction"] + [row(name, 0, 17, base)]
                    )
                    projected = projection.calculate(j, **plan)
                at = max(i for i, g in enumerate(projected.groups()) if g == i)
                first = projection.stage(j, plan, at)
                self.assertEqual(first["shared_blocks"], 1)
                changed = j.read(name, first["staged"])
                second = projection.calculate(j, **plan, revision=first["staged"])
                np.testing.assert_array_equal(
                    second.before, [changed[t] for t in projected.indices]
                )

    def test_grid_changes_after_parent_refits_its_scale(self):
        from test_portable_gguf_split import pack, shard

        model = self.p / "q.gguf"
        model.write_bytes(
            shard([("W", 2, (2, 32), (pack("e", 0.25) + b"\x88" * 16) * 2)])
        )
        j = Project(model, self.p / "h")
        plan = dict(
            scales=[0.1, 1.0, 2.0, 100.0],
            direction=[row("W", 0, 0, 1.0), row("W", 0, 3, -2.0)],
        )
        a = projection.stage(j, plan, 3)
        b = projection.stage(j, plan, 0, parent=a["staged"])
        self.assertTrue(b["columns"][0]["before"] > 2)
        after = j.read("W", b["staged"])
        self.assertEqual(after[0, 0], b["rows"][0]["stored"][0])
        self.assertEqual(np.count_nonzero(after[0, 1:3]), 0)
        j.bake(b["staged"], self.p / "finished", weights_only=True)
        np.testing.assert_array_equal(
            open_model(self.p / "finished/model/q.gguf").read("W"), after
        )

    def test_wrong_prediction_aborts_commit(self):
        np.save(self.p / "W.npy", np.eye(2, dtype="f2"))
        j = Project(self.p / "W.npy", self.p / "H")
        plan = dict(scales=[1.0], direction=[row("array", 0, 0, 0.75)])
        with patch.object(projection, "_direct", return_value=np.array([1.73])):
            with self.assertRaisesRegex(ValueError, "differs from forecast"):
                projection.stage(j, plan, 0)
        self.assertEqual(j.ledger.list(), [])

    def test_joint_screen_deduplicates(self):
        from test_portable_gguf_split import pack, shard

        model = self.p / "q.gguf"
        a = b"\x8c" + b"\x88" * 15
        b = b"\x88\x8b" + b"\x88" * 14
        model.write_bytes(
            shard([("W", 2, (2, 32), pack("e", 0.25) + a + pack("e", 0.25) + b)])
        )
        j = Project(model, self.p / "h")
        x = lambda a, b: [a, b] + [0.0] * 30
        panel = dict(
            split="validation",
            batches=[1, 3],
            repeats=2,
            cases=[
                dict(id="one", input=x(1, 1), accept=[1]),
                dict(id="two", input=x(1, 0), accept=[0]),
                dict(id="three", input=x(0, 1), accept=[1]),
            ],
        )
        plan = dict(
            scales=[0.0, 1.0, 1.0, 1e55],
            layers=[dict(weight="W")],
            direction=[row("W", 1, 1, 0.5), row("W", 1, 2, -0.25)],
        )
        decision = screen(j, plan, panel, stage=True, check_all=True)
        self.assertEqual(
            decision["storage"],
            dict(distinct=1, rejected=1, unchanged=1, shared_blocks=1),
        )
        self.assertEqual(decision["rows"][1]["gains"], ["one"])
        self.assertEqual(decision["rows"][2]["representative"], 1)
        self.assertFalse(decision["rows"][3]["passes"])
        self.assertEqual(decision["selected"], 1)
        self.assertEqual(j.read("W", decision["revision"])[1, 1], 1.25)
        same = screen(j, dict(plan, scales=[0]), panel)
        self.assertIsNone(same["selected"])

    def test_tfjs_grid_and_repeated_directions(self):
        model = self.p / "model.json"
        (self.p / "x").write_bytes(bytes([16, 0, 0, 8]))
        model.write_text(
            json.dumps(
                dict(
                    weightsManifest=[
                        dict(
                            paths=["x"],
                            weights=[
                                dict(
                                    name="w",
                                    shape=[2, 2],
                                    dtype="float32",
                                    quantization=dict(
                                        dtype="uint8", min=0, scale=0.0625
                                    ),
                                )
                            ],
                        )
                    ],
                    format="layers-model",
                    modelTopology={},
                )
            )
        )
        j = Project(model, self.p / "h")
        plan = dict(scales=[-0.5, 0, 1, 10, 40, 10000], direction=[row("w", 1, 0, 0.2)])
        result = projection.stage(j, plan, 2)
        self.assertEqual(result["rejected"], 2)
        self.assertEqual(j.read("w", result["staged"])[1, 0], 0.1875)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            projection.forecast(j, dict(plan, direction=plan["direction"] * 2))

    @unittest.skipUnless(
        find_spec("tflite") and find_spec("ai_edge_litert"), "TFLite writer"
    )
    def test_tflite_channel_order(self):
        from test_portable_lite import build

        model = self.p / "demo.tflite"
        build(model, quantized=True)
        j = Project(model, self.p / "history")
        key = "layer/kernel"
        plan = dict(
            scales=[0.1, 1, 800], direction=[row(key, 0, 1, 0.04), row(key, 1, 0, 0.04)]
        )
        result = projection.stage(j, plan, 1)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["rows"][1]["stored"], [3 / 64, 1 / 32])

    @unittest.skipUnless(find_spec("zstandard"), "Strata fixtures")
    def test_shared_vector_code(self):
        from test_portable_strata import _manifest

        from workshop_core.strata import pair_codebook

        draft = _manifest(self.p, mtp=True)
        host = _manifest(self.p)
        r = pair_codebook(draft, host, self.p / "linked")
        j = Project(self.p / "linked" / r["entry"], self.p / "history")
        key = "layers.0.experts.1.gate_up"
        plan = dict(
            scales=[1, 2, 3, -1], direction=[row(key, 0, 0, 0.5), row(key, 0, 1, 2.25)]
        )
        model = j.read(key)
        self.assertEqual(list(model[0, :2]), [0.25, 0.5])
        # Codebook offers [3,2] and [1,11] but no [3,11].
        ones = [
            projection.forecast(j, dict(plan, direction=[one]))["rows"][0]["stored"][0]
            for one in plan["direction"]
        ]
        self.assertEqual(ones, [0.75, 2.75])
        together = projection.stage(j, plan, 0)
        self.assertEqual(together["shared_blocks"], 1)
        self.assertEqual(together["rows"][0]["stored"], [0.25, 2.75])
        self.assertEqual(together["rows"][0]["erased"], 1)
        self.assertEqual(list(j.read(key, together["staged"])[0, :2]), [0.25, 2.75])


if __name__ == "__main__":
    unittest.main()
