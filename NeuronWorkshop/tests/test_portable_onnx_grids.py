"""Integer ONNX grids, actual runtime replay, ambiguous uses and padded storage."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from workshop_core import Project
from workshop_core.diagnostics import inspect_tensor
from workshop_core.evaluation import evaluate, replay_check
from workshop_core.formats import open_model
from workshop_core.history import undo, verify_bake
from workshop_core.runners import OnnxRuntime

AVAILABLE = all(
    importlib.util.find_spec(k) is not None for k in ("onnx", "onnxruntime")
)
if AVAILABLE:
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh


def _file(path, nodes, tensors, inputs, outputs, *, opset=21, external=False):
    graph = h.make_graph(nodes, "application", inputs, outputs, tensors)
    versions = [h.make_opsetid("", opset)]
    if any(n.domain == "com.microsoft" for n in nodes):
        versions.append(h.make_opsetid("com.microsoft", 1))
    net = h.make_model(graph, opset_imports=versions, ir_version=10)
    if external:
        onnx.save(
            net,
            path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=path.stem + ".bin",
            size_threshold=0,
        )
    else:
        onnx.save(net, path)
    return path


def _run(path, inputs):
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    handle = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    return handle.run(None, inputs)[0]


def _weight(name, dtype, shape, raw):
    t = T()
    t.name = name
    t.dims.extend(shape)
    t.data_type = dtype
    t.raw_data = raw
    return t


def _nibbles(array, padding=12):
    a = np.asarray(array, "i2").ravel().tolist()
    if len(a) % 2:
        a.append(padding)
    return bytes(((x & 15) | ((y & 15) << 4)) for x, y in zip(a[::2], a[1::2]))


def _one(key, index, value):
    return dict(
        edits=[dict(op="set", slice=index, value=value, target=key)],
        limits=dict(collateral=0, erased=0),
    )


def _matrix(path, *, external=False, extra=(), overrides=()):
    q = np.diag([4, 3]).astype("i1")
    scale = np.array([0.25, 0.25], "<f4")
    regs = [
        nh.from_array(a, key)
        for key, a in [("low", q), ("mult", scale), ("zero", np.zeros(2, "i1"))]
    ]
    ops = [
        h.make_node("DequantizeLinear", ["low", "mult", "zero"], ["W"], axis=1),
        h.make_node("MatMul", ["X", "W"], ["Y"]),
    ]
    args = [h.make_tensor_value_info("X", T.FLOAT, [None, 2]), *overrides]
    return _file(
        path,
        ops + list(extra),
        regs,
        args,
        [h.make_tensor_value_info("Y", T.FLOAT, [None, 2])],
        external=external,
    )


@unittest.skipUnless(AVAILABLE, "Requires ONNX and ONNX Runtime")
class Grids(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)

    def test_qdq_grade_bake_restore_in_two_physical_forms(self):
        panel = dict(
            split="test",
            repeats=3,
            batches=[1, 3],
            cases=[
                dict(id="a", input=[1.0, 1.0], accept=[1]),
                dict(id="b", input=[1.0, 0.5], accept=[0]),
                dict(id="c", input=[0.0, 1.0], accept=[1]),
            ],
        )
        for use in (False, True):
            d = self.d / str(use)
            d.mkdir()
            path = _matrix(d / "m.onnx", external=use)
            j = Project(path, d / "hist")
            slot = j.model.slot("low")
            self.assertTrue(slot.input_first)
            self.assertEqual(slot.layout()["channels"], 2)
            np.testing.assert_array_equal(
                slot.round_point([1, 1], [0.89, 1.12, 1.2]), [1.0, 1.0, 1.25]
            )
            for name in ("mult", "zero"):
                with self.assertRaises(ValueError):
                    j.model.slot(name)
            with self.assertRaises(ValueError):
                j.stage(_one("low", [1, 1], 0.78))
            with self.assertRaises(ValueError):
                j.stage(_one("low", [1, 1], 50.0))
            point = j.stage(_one("low", [1, 1], 1.25))
            runner = OnnxRuntime(layers=["Y"])
            report = evaluate(j, point, panel, runner)
            self.assertEqual(report["summary"]["gains"], ["a"])
            self.assertTrue(report["summary"]["eligible"])
            j.bake(
                point, d / "bake", evidence=report, replay=replay_check(report, runner)
            )
            verify_bake(d / "bake")
            native = _run(d / "bake/model/m.onnx", {"X": np.eye(2, dtype="f")})
            np.testing.assert_array_equal(native, np.diag([1.0, 1.25]))
            self.assertTrue(undo(d / "bake", j.root, d / "before")["exact_files"])

    def test_ambiguous_constant_and_graph_overrides(self):
        for i, extra in enumerate(
            [
                [h.make_node("Identity", ["low"], ["other"])],
                [
                    h.make_node(
                        "DequantizeLinear", ["low", "mult", "zero"], ["W2"], axis=0
                    )
                ],
                [
                    h.make_node(
                        "DequantizeLinear", ["low", "mult", "zero"], ["W2"], axis=55
                    )
                ],
            ]
        ):
            model = open_model(_matrix(self.d / f"case{i}.onnx", extra=extra))
            with self.assertRaises(ValueError):
                model.slot("low")
        m = open_model(
            _matrix(
                self.d / "variable.onnx",
                overrides=[h.make_tensor_value_info("mult", T.FLOAT, [2])],
            )
        )
        with self.assertRaises(ValueError):
            m.slot("low")
        self.assertIn("override", m.slots["low"].locked)

    def test_int4_odd_length_preserves_unused_nibble(self):
        if not hasattr(T, "INT4"):
            self.skipTest("Requires INT4")
        for signed in (True, False):
            dtype = T.INT4 if signed else T.UINT4
            a = np.array([[3, 2, 1], [5, 0, 7], [4, 6, 2]], "i1") * (
                -1 if signed else 1
            )
            grid = np.array([0.25, 0.5, 0.125], "<f4")
            items = [
                _weight("q", dtype, a.shape, _nibbles(a)),
                nh.from_array(grid, "rate"),
                _weight("z", dtype, [3], b"\0\0"),
            ]
            op = h.make_node("DequantizeLinear", ["q", "rate", "z"], ["w"], axis=-1)
            out = [h.make_tensor_value_info("w", T.FLOAT, [3, 3])]
            path = _file(self.d / f"odd{signed}.onnx", [op], items, [], out)
            j = Project(path, self.d / f"j{signed}")
            expected = (a * grid).astype("<f4")
            np.testing.assert_array_equal(j.read("q"), expected)
            answer = -0.125 if signed else 1.25
            index = j.stage(_one("q", [2, 2], answer))
            raw = j.overlay(index).resolve("q")
            self.assertEqual(raw[-1] >> 4, 12)
            expected[-1, -1] = answer
            np.testing.assert_array_equal(j.read("q", index), expected)
            self.assertEqual(j.compare("base", index)["tensors"][0]["index"], [2, 2])
            j.bake(index, self.d / f"end{signed}", weights_only=True)
            saved = onnx.load(str(self.d / f"end{signed}/model" / path.name))
            onnx.checker.check_model(saved)
            actual = nh.to_array(saved.graph.initializer[0]).astype(np.float32) * grid
            np.testing.assert_array_equal(actual, expected)

    def test_blocked_qdq_tiles(self):
        # Negative axis and a partial last block with two trailing coordinates.
        a = np.arange(80, dtype="i1").reshape(2, 5, 8)
        scale = np.arange(1, 49, dtype="f").reshape(2, 3, 8) / 32
        z = np.arange(48, dtype="i1").reshape(scale.shape)
        items = [nh.from_array(v, k) for k, v in (("q", a), ("s", scale), ("off", z))]
        op = h.make_node(
            "DequantizeLinear", ["q", "s", "off"], ["w"], axis=-2, block_size=2
        )
        out = [h.make_tensor_value_info("w", T.FLOAT, a.shape)]
        path = _file(self.d / "blocks.onnx", [op], items, [], out, external=True)
        j = Project(path, self.d / "log")
        ref = (a - z.repeat(2, axis=1)[:, :5]) * scale.repeat(2, axis=1)[:, :5]
        np.testing.assert_array_equal(j.read("q"), ref)
        with patch("workshop_core.streaming.ELEMENTS", 13):
            ix = (1, 4, 7)
            revised = ref.copy()
            revised[ix] += scale[-1, -1, -1]
            rev = j.stage(_one("q", list(ix), float(revised[ix])))
            np.testing.assert_array_equal(j.read("q", rev), revised)
            self.assertEqual(inspect_tensor(j, "q", rev, against="base")["changed"], 1)
            j.bake(rev, self.d / "stored", weights_only=True)
        np.testing.assert_array_equal(
            _run(self.d / "stored/model/blocks.onnx", {}), revised
        )

    def test_exported_dynamic_quantization(self):
        from onnxruntime.quantization import QuantType, quantize_dynamic

        rng = np.random.default_rng(72)
        w = rng.normal(size=(35, 27)).astype("<f4")
        x = rng.normal(size=(4, 35)).astype("<f4")
        op = h.make_node("MatMul", ["X", "weights"], ["Y"], name="dense")
        src = _file(
            self.d / "dense.onnx",
            [op],
            [nh.from_array(w, "weights")],
            [h.make_tensor_value_info("X", T.FLOAT, [None, 35])],
            [h.make_tensor_value_info("Y", T.FLOAT, [None, 27])],
            opset=17,
        )
        dst = self.d / "dynamic.onnx"
        quantize_dynamic(src, dst, per_channel=True, weight_type=QuantType.QInt8)
        j = Project(dst, self.d / "log")
        slot = next(
            v
            for v in j.model.slots.values()
            if v.name.endswith("_quantized") and v.shape == w.shape
        )
        self.assertTrue(slot.editable, slot.locked)
        self.assertEqual(slot.codec, "MatMulInteger")
        model = j.read(slot.name)
        self.assertLess(
            float(np.max(np.abs(w - model))), float(np.max(np.abs(w))) / 250
        )
        r = j.stage(_one(slot.name, [15, 8], 0.0))
        j.bake(r, self.d / "baked", weights_only=True)
        result = _run(self.d / "baked/model/dynamic.onnx", {"X": x})
        before = _run(dst, {"X": x})
        actual = np.any(before != result, axis=0)
        self.assertEqual(np.flatnonzero(actual).tolist(), [8])

    def test_nbits_padded_rows_and_zero_points(self):
        rng = np.random.default_rng(4481)
        n, k, block = 9, 39, 16
        q = rng.integers(0, 16, size=(n, 48), dtype="u1")
        mult = (rng.integers(1, 10, size=(n, 3)) / 32).astype("<f4")
        for mode in ["implicit", "packed"]:
            zp = (
                rng.integers(3, 14, size=(n, 3), dtype="u1")
                if mode == "packed"
                else np.full((n, 3), 8, "u1")
            )
            values = (q.astype(float) - zp.repeat(block, axis=1)) * mult.repeat(
                block, axis=1
            )
            weights = np.frombuffer(_nibbles(q), "u1").reshape(n, 3, 8)
            items = [nh.from_array(weights, "compact"), nh.from_array(mult, "scale")]
            if mode == "packed":
                z = np.array([list(_nibbles(row, 0)) for row in zp], dtype="u1")
                items.append(nh.from_array(z, "zero"))
            op = h.make_node(
                "MatMulNBits",
                ["x", "compact", "scale"] + (["zero"] if mode == "packed" else []),
                ["y"],
                K=k,
                N=n,
                bits=4,
                block_size=block,
                domain="com.microsoft",
            )
            entry = self.d / (mode + ".onnx")
            path = _file(
                entry,
                [op],
                items,
                [h.make_tensor_value_info("x", T.FLOAT, [None, k])],
                [h.make_tensor_value_info("y", T.FLOAT, [None, n])],
                external=True,
            )
            x = np.eye(k, dtype="f")
            ref = values[:, :k]
            np.testing.assert_allclose(
                _run(path, {"x": x}), ref.T, rtol=1e-5, atol=1e-5
            )
            j = Project(path, self.d / ("history-" + mode))
            slot = j.model.slot("compact")
            self.assertEqual(slot.shape, (n, k))
            self.assertEqual(slot.physical, (n, 3, 8))
            np.testing.assert_array_equal(j.read("compact"), ref)
            with patch("workshop_core.streaming.ELEMENTS", 97):
                ix = (8, 38)
                result = ref.copy()
                result[ix] += mult[-1, -1] * (1 if q[ix] < 14 else -1)
                rev = j.stage(_one("compact", list(ix), float(result[ix])))
                packed = j.overlay(rev).resolve("compact")
                self.assertEqual(
                    sum(int(a != b) for a, b in zip(weights.tobytes(), packed)), 1
                )
                self.assertEqual(packed[-4:], weights.tobytes()[-4:])
                target = self.d / ("result-" + mode)
                j.bake(rev, target, weights_only=True)
            saved = target / "model" / entry.name
            np.testing.assert_allclose(
                _run(saved, {"x": x}), result.T, rtol=1e-5, atol=1e-5
            )

    def test_integer_feeds_and_convolution_grid(self):
        ops = [
            h.make_node(
                "QLinearConv",
                ["x", "sx", "zx", "w", "sw", "zw", "sy", "zy"],
                ["y"],
                kernel_shape=[1, 1],
            )
        ]
        w = np.array([2, 3], "i1").reshape(2, 1, 1, 1)
        values = [
            ("x", np.array(1.0, "f"), np.array(0, "u1")),
            ("w", np.array([0.5, 1.0], "f"), np.array([0, 1], "i1")),
            ("y", np.array(1.0, "f"), np.array(0, "u1")),
        ]
        constants = [nh.from_array(w, "w")]
        for k, s, z in values:
            constants.extend([nh.from_array(s, "s" + k), nh.from_array(z, "z" + k)])
        path = _file(
            self.d / "conv.onnx",
            ops,
            constants,
            [h.make_tensor_value_info("x", T.UINT8, [None, 1, 1, 1])],
            [h.make_tensor_value_info("y", T.UINT8, [None, 2, 1, 1])],
            opset=17,
        )
        j = Project(path, self.d / "hist")
        np.testing.assert_array_equal(j.read("w").reshape(-1), [1.0, 2.0])
        rev = j.stage(_one("w", [0, 0, 0, 0], 4.0))
        result = evaluate(
            j,
            rev,
            dict(cases=[dict(id="x", input=[[[3]]], accept=[[[[12]], [[6]]]])]),
            OnnxRuntime(task="values"),
        )
        self.assertTrue(result["summary"]["eligible"])
        with self.assertRaises(ValueError):
            evaluate(
                j,
                rev,
                dict(cases=[dict(id="x", input=[[[264]]], accept=[1])]),
                OnnxRuntime(task="values"),
            )
