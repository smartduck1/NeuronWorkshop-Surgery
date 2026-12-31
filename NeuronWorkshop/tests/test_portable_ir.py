"""Run IR parsing without the framework. Exercise actual CPU outputs and intermediate replacement when available."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workshop_core import Project, open_model
from workshop_core.causal import compare_sites
from workshop_core.evaluation import evaluate, replay_check
from workshop_core.history import undo, verify_bake
from workshop_core.runners import runner_from_config


def change(target):
    return {
        "edits": [{"op": "set", "target": target, "slice": [1, 1], "value": 1.25}],
        "limits": {"collateral": 0, "erased": 0},
    }


def layer(i, name, at=0, dtype="f32", shape="2,2", size=16):
    dims = "".join(f"<dim>{n}</dim>" for n in shape.split(",") if n)
    return f'<layer id="{i}" name="{name}" type="Const"><data element_type="{dtype}" offset="{at}" size="{size}" shape="{shape}"/><output><port id="0">{dims}</port></output></layer>'


class ReadPair(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.file = self.d / "final model.xml"
        self.weights = self.file.with_suffix(".bin")
        self.weights.write_bytes(
            np.diag([1.0, 0.75]).astype("<f4").tobytes() + b"padding!"
        )

    def write(self, *layers):
        self.file.write_text(
            '<net version="11"><layers>' + "".join(layers) + "</layers><edges/></net>",
            encoding="utf8",
        )
        return self.file

    def test_shared_range_and_baked_copy(self):
        j = Project(self.write(layer(0, "abc"), layer(3, "def")), self.d / "edits")
        self.assertEqual(j.model.info["shared"], {"@shared.0.2": ["abc", "def"]})
        self.assertEqual(j.model.inspect()["editable"], 1)
        with self.assertRaises(ValueError):
            j.stage(change("abc"))
        rev = j.stage(change("@shared.0.2"))
        self.assertEqual(j.model.read("@shared.0.2")[1, 1], 0.75)
        j.bake(rev, self.d / "delivery", weights_only=True)
        verify_bake(self.d / "delivery")
        path = self.d / "delivery/model" / self.file.name
        self.assertEqual(path.read_bytes(), self.file.read_bytes())
        self.assertEqual(path.with_suffix(".bin").read_bytes()[-8:], b"padding!")
        self.assertEqual(open_model(path).read("@shared.0.2")[1, 1], 1.25)
        self.assertTrue(
            undo(self.d / "delivery", j.root, self.d / "original")["exact_files"]
        )

    def test_invalid_and_opaque(self):
        a = layer(1, "w")
        j = open_model(self.write(a, layer(2, "w", shape="4")))
        self.assertEqual(j.info["shared"], {"@shared.0.2": ["w#1", "w#2"]})
        self.assertFalse(j.slots["@shared.0.2"].editable)
        self.assertFalse(
            open_model(self.write(layer(0, "id", dtype="i32"))).slots["id"].editable
        )
        for bad in [
            layer(1, "dup"),
            layer(2, "partial", at=8),
            layer(2, "past", at=16),
            layer(2, "badshape", shape="2"),
            layer(2, "invalid", dtype="ff32"),
            layer(2, "malformed", at=-1),
            "<layer><layers/></layer>",
            "<other offset='0'/>",
            layer(2, "w", shape="1,4").replace("<dim>4</dim>", "<dim>1</dim>"),
        ]:
            with self.subTest(error=bad), self.assertRaises(ValueError):
                open_model(self.write(a, bad))
        for bad in (
            b'<!DOCTYPE net [<!ENTITY x "1">]>',
            b"\x00",
            b"<?xml version='1.0' encoding='utf-16'?>",
        ):
            self.write(a)
            self.file.write_bytes(bad + self.file.read_bytes())
            with self.assertRaises(ValueError):
                open_model(self.file)
        self.write(a)
        with self.assertRaises(ValueError):
            open_model(self.weights, trusted=True)
        self.weights.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            open_model(self.file)


@unittest.skipUnless(importlib.util.find_spec("openvino"), "Requires OpenVINO")
class Native(unittest.TestCase):
    def setUp(self):
        os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
        import openvino as ov
        from openvino import opset13 as op

        self.ov = ov
        self.op = op
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.file = self.d / "demo.xml"

    def graph(self):
        op = self.op
        x = op.parameter([-1, 2], np.float32, name="observed")
        w = op.constant(np.diag([1.0, 0.75]).astype("f"), name="map")
        h = op.matmul(x, w, False, False, name="project")
        k = op.relu(h, name="hidden")
        y = op.add(k, op.constant(np.zeros(2, dtype="f"), name="bias"), name="readout")
        y.output(0).get_tensor().set_names({"logits"})
        return self.ov.Model([y], [x], "portable")

    def test_native_versions_and_compression(self):
        panel = dict(
            split="test",
            repeats=3,
            batches=[1, 3],
            cases=[
                dict(id="a", input={"observed": [1.0, 1.0]}, accept=[1]),
                dict(id="b", input={"observed": [1.0, 0.5]}, accept=[0]),
                dict(id="c", input={"observed": [0.0, 1.0]}, accept=[1]),
            ],
        )
        for mode in ("IR_V10", "IR_V11", "saved"):
            dest = self.d / mode
            dest.mkdir()
            xml = dest / "demo.xml"
            target = "map"
            if mode == "saved":
                self.ov.save_model(self.graph(), xml)
                target = "map_compressed"
            else:
                self.ov.serialize(self.graph(), xml, version=mode)
            project = Project(xml, dest / "edits")
            rev = project.stage(change(target))
            runtime = {"type": "openvino", "layers": ["project", "hidden"]}
            if mode != "IR_V10":
                runtime["output"] = "logits"
            r = runner_from_config(runtime)
            evidence = evaluate(project, rev, panel, r)
            self.assertEqual(evidence["summary"]["gains"], ["a"])
            self.assertTrue(evidence["summary"]["eligible"])
            project.bake(
                rev, dest / "bake", evidence=evidence, replay=replay_check(evidence, r)
            )
            verify_bake(dest / "bake")
            actual = self.ov.Core().compile_model(dest / "bake/model/demo.xml", "CPU")
            np.testing.assert_array_equal(
                actual([np.eye(2, dtype="f")])[0], np.diag([1.0, 1.25])
            )
            self.assertTrue(
                undo(dest / "bake", project.root, dest / "source")["exact_files"]
            )

    def test_actual_interventions_and_control(self):
        self.ov.serialize(self.graph(), self.file, version="IR_V11")
        p = Project(self.file, self.d / "history")
        rev = p.stage(change("map"))
        runtime = {"type": "openvino", "layers": ["project", "hidden"]}
        plan = {
            "good": 1,
            "bad": 0,
            "input": [1.0, 1.0],
            "groups": {"both": ["project", "hidden"]},
        }
        res = compare_sites(p, rev, runtime, plan)
        self.assertEqual(len(res["effects"]), 3)
        for e in res["effects"]:
            self.assertEqual((e["restoration"], e["reverse_restoration"]), (1.0, 1.0))
            self.assertTrue(e["self_copy"])
        for key in ("readout", "missing", "observed"):
            with self.assertRaises(ValueError):
                compare_sites(
                    p, rev, dict(runtime, layers=[key]), dict(plan, groups={})
                )

    def test_multi_input_and_output_restrictions(self):
        op = self.op
        x = op.parameter([-1, 2], np.int32, name="order")
        y = op.parameter([-1, 2], np.float32, name="feature")
        z = op.add(op.convert(x, np.float32), y, name="add")
        x2 = op.multiply(z, op.constant(np.array(2.0, dtype="f"), name="double"))
        graph = self.ov.Model([z, x2], [x, y])
        self.ov.serialize(graph, self.file)
        request = {
            "batch_size": 1,
            "items": [{"id": "q", "input": {"order": [0, 1], "feature": [1.5, 3.0]}}],
        }
        cfg = {"type": "openvino", "task": "values", "output": 1}
        run = runner_from_config(cfg)
        self.assertEqual(run(self.file, request)["rows"][0]["answer"], [3.0, 8.0])
        for bad in (
            {"order": [2.0, 0.0]},
            {"order": [0.2, 0.0], "feature": [1.0, 1.0]},
            [1, 2],
        ):
            with self.assertRaises(ValueError):
                run(self.file, dict(request, items=[dict(id="q", input=bad)]))
        for where in ("missing", 2, -1):
            with self.assertRaises(ValueError):
                runner_from_config(dict(cfg, output=where))(self.file, request)
