"""ONNX Runtime Web adapter for the self-contained browser edition.

Graphs pass as a local in-memory file. Batched numerical inputs and outputs
use a byte-preserving transport. No weights, activations or calls leave the tab.
"""

from __future__ import annotations

import base64
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import WorkshopError, digest, keys, loads, name_ok, require, shape_ok
from .formats import open_model
from .onnx_proto import observable
from .runners import OnnxRuntime

VERSION = "1.31.1"
BINARY_SHA256 = "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d"
TYPES = {
    k: np.dtype(v)
    for k, v in {
        "float32": "<f4",
        "float64": "<f8",
        "float16": "<f2",
        "bool": "?",
        "int8": "i1",
        "int16": "<i2",
        "int32": "<i4",
        "int64": "<i8",
        "uint8": "u1",
        "uint16": "<u2",
        "uint32": "<u4",
        "uint64": "<u8",
    }.items()
}


def _encode(value):
    a = np.asarray(value, order="C")
    require(
        a.dtype.name in TYPES and a.dtype == TYPES[a.dtype.name],
        "Unsupported ONNX input type",
    )
    return dict(
        type=a.dtype.name,
        dims=list(a.shape),
        raw=base64.b64encode(a.tobytes()).decode("ascii"),
    )


def _decode(value):
    keys(value, ["type", "dims", "raw"])
    shape = shape_ok(value["dims"])
    require(value["type"] in TYPES, "Unsupported ONNX output type")
    dtype = TYPES[value["type"]]
    b = base64.b64decode(value["raw"], validate=True)
    require(
        len(b) == math.prod(shape) * dtype.itemsize, "ONNX returned incomplete data"
    )
    return np.frombuffer(b, dtype).reshape(shape)


def _call(action, data):
    require(
        sys.platform == "emscripten",
        "Reopen this report in browser Workshop for ONNX Runtime Web replay",
    )
    from js import workshopORT
    from pyodide.ffi import run_sync

    try:
        return loads(
            run_sync(
                workshopORT(
                    action, json.dumps(data, separators=(",", ":"), allow_nan=False)
                )
            )
        )
    except Exception as error:
        raise WorkshopError(
            "Browser ONNX execution failed. Use a browser with WebAssembly stack switching and a supported graph. "
            + str(error)[:330]
        ) from error


class _Session:
    """Adapt an isolated WebAssembly session to the shared native batching logic."""

    def __init__(self, model, path):
        self.shapes = {}
        for item in model.graph.graph.input:
            if item.type.HasField("tensor_type"):
                value = item.type.tensor_type
                self.shapes[item.name] = model.onnx.TensorProto.DataType.Name(
                    value.elem_type
                ).lower()
        meta = _call("start", dict(path=str(path)))
        keys(meta, ["version", "inputs", "outputs"])
        require(meta["version"] == VERSION, "Unexpected ONNX Runtime Web build")
        self.inputs = []
        for key in meta["inputs"]:
            name_ok(key)
            require(key in self.shapes, "Unsupported ONNX input " + key)
            self.inputs.append(
                SimpleNamespace(name=key, type="tensor(" + self.shapes[key] + ")")
            )
        self.outputs = [SimpleNamespace(name=name_ok(n)) for n in meta["outputs"]]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, names, feed):
        result = _call(
            "predict", dict(names=names, feed={k: _encode(v) for k, v in feed.items()})
        )
        require(
            type(result) is list and len(result) == len(names),
            "Wrong number of ONNX runtime outputs",
        )
        return [_decode(tensor) for tensor in result]


class WebOnnx(OnnxRuntime):
    """Use ONNX Runtime Web for native inference in the worker on the exact supplied checkpoint."""

    def __init__(self, *, output=None, task="class", layers=()):
        super().__init__(output=output, task=task, layers=layers, provider="wasm")
        self.identity = digest(
            ["onnxruntime-web.v1", VERSION, BINARY_SHA256, output, task, self.layers]
        )

    def __call__(self, path, request):
        model = open_model(path)
        require(model.format == "onnx", "Use an ONNX checkpoint with this runtime")
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder) / "instrumented.onnx"
            temp.write_bytes(observable(model, self.layers))
            try:
                session = _Session(model, temp)
                return self._predict(session, request)
            finally:
                if sys.platform == "emscripten":
                    _call("close", {})
