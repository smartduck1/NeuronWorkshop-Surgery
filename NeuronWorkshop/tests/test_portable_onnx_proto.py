"""The offline graph reader uses an independently packaged ONNX descriptor."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from workshop_core.common import WorkshopError
from workshop_core.formats import open_model
from workshop_core.onnx_proto import compact, observable, toolkit
from workshop_core.runners import OnnxRuntime
from workshop_core.wasm_onnx import TYPES, WebOnnx, _decode, _encode

try:
    import google.protobuf.message_factory as factory
except ImportError:
    factory = None
can_read = hasattr(factory, "GetMessageClass")


def matrix(onnx, folder, *, external=False, metadata=True):
    m = onnx.ModelProto()
    m.ir_version = 9
    m.opset_import.add().version = 18
    m.graph.name = "sign"
    w = m.graph.initializer.add(name="W", data_type=onnx.TensorProto.FLOAT, dims=[2, 2])
    weights = np.asarray([[2, -2], [1, -1]], dtype="<f4")
    if external:
        (folder / "values").write_bytes(b"HDR" + weights.tobytes() + b"TAIL")
        w.data_location = onnx.TensorProto.EXTERNAL
        for key, value in [("location", "values"), ("offset", "3"), ("length", "16")]:
            w.external_data.add(key=key, value=value)
    else:
        w.float_data.extend(weights.ravel().tolist())
    m.graph.node.add(op_type="MatMul", input=["samples", "W"], output=["hidden"])
    m.graph.node.add(op_type="Relu", input=["hidden"], output=["logits"])
    fields = [(m.graph.input, "samples"), (m.graph.output, "logits")]
    if metadata:
        fields.append((m.graph.value_info, "hidden"))
    for dst, name in fields:
        t = dst.add(name=name).type.tensor_type
        t.elem_type = onnx.TensorProto.FLOAT
        t.shape.dim.add().dim_param = "Batch"
        t.shape.dim.add().dim_value = 2
    p = folder / "small.onnx"
    p.write_bytes(m.SerializeToString())
    return p


@unittest.skipUnless(can_read, "Install Protobuf 5 or later")
class CompactTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.onnx = compact()
        swap = patch("workshop_core.onnx_proto.toolkit", return_value=self.onnx)
        swap.start()
        self.addCleanup(swap.stop)

    def test_actual_reader_without_native_package(self):
        with patch.dict(sys.modules, {"onnx": None}):
            self.assertIs(toolkit(), self.onnx)
        path = matrix(self.onnx, self.root)
        m = open_model(path)
        self.assertEqual(m.format, "onnx")
        np.testing.assert_array_equal(m.read("W"), [[2, -2], [1, -1]])
        self.assertEqual(m.info["opsets"], [18])
        self.assertEqual(m.info["external"], 0)

    def test_external_and_typed_roundtrip_and_trace(self):
        for external in [True, False]:
            with self.subTest(external=external):
                path = matrix(self.onnx, self.root, external=external)
                original = path.read_bytes()
                model = open_model(path)
                self.assertEqual(model.info["external"], int(external))
                payload = {"W": np.eye(2, dtype="<f4").tobytes()}
                folder = self.root / str(external)
                folder.mkdir()
                model.write(folder, payload)
                other = open_model(folder / path.name)
                model.verify_container(other, payload)
                np.testing.assert_array_equal(other.read("W"), np.eye(2))
                loaded = self.onnx.ModelProto.FromString(observable(other, ["hidden"]))
                self.assertEqual(
                    [o.name for o in loaded.graph.output], ["logits", "hidden"]
                )
                t = loaded.graph.initializer[0]
                self.assertEqual(t.raw_data, payload["W"])
                self.assertFalse(t.external_data)
                self.assertEqual(path.read_bytes(), original)
                if external:
                    self.assertEqual(
                        (folder / "values").read_bytes(),
                        b"HDR" + payload["W"] + b"TAIL",
                    )
                    self.assertNotEqual(
                        (folder / "values").read_bytes(),
                        (self.root / "values").read_bytes(),
                    )

    def test_missing_unknown_or_duplicate_trace(self):
        p = matrix(self.onnx, self.root, metadata=False)
        model = open_model(p)
        with self.assertRaisesRegex(WorkshopError, "value_info"):
            observable(model, ["hidden"])
        with self.assertRaisesRegex(WorkshopError, "Unknown"):
            observable(model, ["typo"])
        with self.assertRaises(WorkshopError):
            WebOnnx(layers=["logits", "logits"])
        self.assertEqual(
            len(
                self.onnx.ModelProto.FromString(
                    observable(model, ["logits"])
                ).graph.output
            ),
            1,
        )

    def test_external_input_in_nested_graph_rejected(self):
        p = matrix(self.onnx, self.root, external=True)
        m = self.onnx.load(p)
        branch = m.graph.node[0].attribute.add(name="then_branch", type=5).g
        branch.initializer.add().CopyFrom(m.graph.initializer[0])
        p.write_bytes(m.SerializeToString())
        with self.assertRaisesRegex(WorkshopError, "top-level"):
            open_model(p)

    def test_bad_schema_and_broken_storage(self):
        p = matrix(self.onnx, self.root)
        v = self.onnx.load(p)
        v.ir_version = 500
        p.write_bytes(v.SerializeToString())
        with self.assertRaisesRegex(WorkshopError, "schema"):
            open_model(p)
        for dtype, field, vals in [
            ("INT8", "int32_data", [128, -1]),
            ("FLOAT", "float_data", [0]),
            ("BOOL", "int32_data", [1, 2]),
        ]:
            with self.subTest(dtype=dtype):
                t = self.onnx.TensorProto(
                    data_type=getattr(self.onnx.TensorProto, dtype), dims=[2]
                )
                getattr(t, field).extend(vals)
                with self.assertRaises(WorkshopError):
                    self.onnx.numpy_helper.to_array(t)

    def test_typed_byte_order(self):
        for dtype, field, vals, kind in [
            ("INT8", "int32_data", [-128, 127], "i1"),
            ("INT16", "int32_data", [-32768, 32655], "<i2"),
            ("UINT8", "int32_data", [0, 255], "u1"),
            ("UINT16", "int32_data", [0, 65535], "<u2"),
            ("UINT32", "uint64_data", [0, 2**32 - 1], "<u4"),
            ("UINT64", "uint64_data", [0, 2**64 - 1], "<u8"),
            ("INT32", "int32_data", [2**31 - 1, -4], "<i4"),
            ("INT64", "int64_data", [-(2**63), 42], "<i8"),
            ("BOOL", "int32_data", [0, 1], "?"),
            ("FLOAT16", "int32_data", [0x3C00, 0xC000], "<u2"),
            ("BFLOAT16", "int32_data", [0x3F80, 0xC000], "<u2"),
            ("FLOAT", "float_data", [-2, 1], "<f4"),
            ("DOUBLE", "double_data", [-1.5, 1.75], "<f8"),
            ("COMPLEX64", "float_data", [-1, 1, 2, 3], "<f4"),
            ("COMPLEX128", "double_data", [2, 3, 4, 5], "<f8"),
        ]:
            with self.subTest(dtype=dtype):
                t = self.onnx.TensorProto(
                    data_type=getattr(self.onnx.TensorProto, dtype), dims=[2]
                )
                getattr(t, field).extend(vals)
                raw = self.onnx.numpy_helper.to_array(t).tobytes()
                self.assertEqual(raw, np.asarray(vals, dtype=kind).tobytes())
                if importlib.util.find_spec("onnx"):
                    import onnx

                    ref = onnx.TensorProto.FromString(t.SerializeToString())
                    self.assertEqual(raw, onnx.numpy_helper.to_array(ref).tobytes())

    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime"), "Install ONNX Runtime"
    )
    def test_compact_reader_with_runtime_and_hidden_values(self):
        p = matrix(self.onnx, self.root, external=True)
        inputs = [
            {"id": str(i), "input": [v, 1]} for i, v in enumerate([1, 0, -1, -2, 3])
        ]
        requested = {"items": inputs, "batch_size": 2}
        out = OnnxRuntime(layers=["hidden"])(p, requested)
        self.assertEqual([v["answer"] for v in out["rows"]], [0, 0, 1, 1, 0])
        self.assertEqual(
            out["rows"][0]["trace"], [dict(layer="hidden", values=[3, -3])]
        )
        self.assertEqual(
            [v["answer"] for v in OnnxRuntime()(p, requested)["rows"]], [0, 0, 1, 1, 0]
        )
        if sys.platform != "emscripten":
            with self.assertRaisesRegex(WorkshopError, "browser"):
                WebOnnx()(p, requested)


class TransportTests(unittest.TestCase):
    def test_wire_encoding_and_shape(self):
        for dtype in TYPES.values():
            for arr in [
                np.asarray(1, dtype=dtype),
                np.arange(12).reshape(4, 3).astype(dtype).T,
                np.empty((2, 0), dtype=dtype),
            ]:
                with self.subTest(dtype=dtype, shape=arr.shape):
                    result = _decode(_encode(arr))
                    self.assertEqual(result.dtype, arr.dtype)
                    self.assertEqual(result.shape, arr.shape)
                    self.assertEqual(result.tobytes(), arr.tobytes())

    def test_transport_rejects_incomplete_payload_and_string(self):
        with self.assertRaises(WorkshopError):
            _encode(np.asarray(["cat"]))
        with self.assertRaisesRegex(WorkshopError, "incomplete"):
            _decode(dict(type="float32", dims=[8], raw="AQID"))
        with self.assertRaises(WorkshopError):
            _decode(dict(type="string", dims=[0], raw=""))
        self.assertNotEqual(WebOnnx().identity, OnnxRuntime().identity)


if __name__ == "__main__":
    unittest.main()
