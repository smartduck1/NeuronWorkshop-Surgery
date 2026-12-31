"""Read and rewrite ONNX graph weights with Protobuf when the native ONNX package is absent.

This module reads an inert, pinned ONNX schema descriptor in an isolated
descriptor pool. It does not run arbitrary graph code or infer new shapes.
Use the native package for graph construction, checking and shape inference.
"""

from __future__ import annotations

import base64
import hashlib
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import WorkshopError, load, optional, require, shape_ok

SCHEMA = "9624effbf57d485ebd8db5eb96c2aaf5f4fbaea486f626843f21a358d7315881"


def _array(item):
    """Decode the schema's packed repeated-value fields into the original little-endian bytes."""
    kind = item.DataType.Name(item.data_type)
    shape = shape_ok(list(item.dims))
    size = math.prod(shape)
    layout = {
        "FLOAT": ("float_data", "<f4"),
        "DOUBLE": ("double_data", "<f8"),
        "INT64": ("int64_data", "<i8"),
        "INT32": ("int32_data", "<i4"),
        "INT16": ("int32_data", "<i2"),
        "INT8": ("int32_data", "i1"),
        "UINT64": ("uint64_data", "<u8"),
        "UINT32": ("uint64_data", "<u4"),
        "UINT16": ("int32_data", "<u2"),
        "UINT8": ("int32_data", "u1"),
        "FLOAT16": ("int32_data", "<u2"),
        "BFLOAT16": ("int32_data", "<u2"),
        "BOOL": ("int32_data", "u1"),
        "COMPLEX64": ("float_data", "<f4"),
        "COMPLEX128": ("double_data", "<f8"),
    }
    require(kind in layout, "Unsupported ONNX typed field")
    field, dtype = layout[kind]
    vals = getattr(item, field)
    require(
        len(vals) == size * (2 if kind.startswith("COMPLEX") else 1),
        "Incomplete ONNX typed array",
    )
    if kind == "BOOL":
        require(all(x in (0, 1) for x in vals), "Malformed ONNX boolean")
    if np.dtype(dtype).kind in "iu":
        limits = np.iinfo(dtype)
        require(
            all(int(limits.min) <= x <= int(limits.max) for x in vals),
            "Typed ONNX value outside its storage range",
        )
    array = np.asarray(vals, dtype=dtype)
    if kind.startswith("COMPLEX"):
        array = array.view("<c8" if kind == "COMPLEX64" else "<c16")
    if kind == "FLOAT16":
        array = array.view("<f2")
    if kind == "BOOL":
        array = array.view("?")
    return array.reshape(shape)


@lru_cache(maxsize=1)
def compact():
    """Return the narrow interface needed for weight operations on ONNX IR 1 through 14."""
    pool = optional("google.protobuf.descriptor_pool", "onnx").DescriptorPool()
    factory = optional("google.protobuf.message_factory", "onnx")
    require(hasattr(factory, "GetMessageClass"), "Use Protobuf 5 or later")
    schema = load(Path(__file__).with_name("onnx-schema.json"))
    data = base64.b64decode(schema["FileDescriptorProto"], validate=True)
    require(
        hashlib.sha256(data).hexdigest() == schema["sha256"] == SCHEMA,
        "ONNX descriptor hash changed",
    )
    pool.AddSerializedFile(data)
    model = factory.GetMessageClass(pool.FindMessageTypeByName("onnx.ModelProto"))
    tensor = factory.GetMessageClass(pool.FindMessageTypeByName("onnx.TensorProto"))

    def read(path, *, load_external_data=False):
        require(not load_external_data, "The compact reader only loads graph messages")
        graph = model()
        graph.ParseFromString(Path(path).read_bytes())
        require(
            graph.HasField("graph")
            and 1 <= graph.ir_version <= 14
            and graph.IsInitialized(),
            "Unsupported ONNX graph. Use the full ONNX package for newer schema revisions.",
        )
        return graph

    return SimpleNamespace(
        load=read,
        ModelProto=model,
        TensorProto=tensor,
        numpy_helper=SimpleNamespace(to_array=_array),
    )


def toolkit():
    """Prefer the installed ONNX implementation. Fall back only when the package is absent."""
    try:
        import onnx
    except ModuleNotFoundError as exc:
        if exc.name != "onnx":
            raise
        try:
            return compact()
        except WorkshopError as error:
            raise WorkshopError(
                "Install Protobuf 5+ for ONNX storage or install the onnx extra. "
                + str(error)
            ) from error
    return onnx


def observable(model, layers=()):
    """Prepare a temporary graph for a numerical runtime. Resolve validated local data explicitly."""
    graph = model.onnx.ModelProto()
    graph.CopyFrom(model.graph)
    original = {entry.name for entry in graph.graph.output}
    wanted = set(layers) - original
    require(original, "No original ONNX output")
    if wanted:
        produced = {n for op in graph.graph.node for n in op.output if n}
        require(wanted <= produced, "Unknown ONNX intermediate")
        known = {x.name: x for x in graph.graph.value_info}
        if not wanted <= known.keys() and hasattr(model.onnx, "shape_inference"):
            inferred = model.onnx.shape_inference.infer_shapes(graph, data_prop=False)
            known.update({x.name: x for x in inferred.graph.value_info})
        for tag in layers:
            if tag in wanted:
                require(
                    tag in known,
                    "Add value_info for the intermediate "
                    + tag
                    + " or use the desktop ONNX extra",
                )
                graph.graph.output.append(known[tag])
    for item in graph.graph.initializer:
        if item.external_data:
            for key in (
                "float_data",
                "int32_data",
                "string_data",
                "int64_data",
                "double_data",
                "uint64_data",
            ):
                require(not getattr(item, key), "Ambiguous external initializer")
            item.raw_data = model.raw(item.name)
            item.ClearField("external_data")
            item.ClearField("data_location")
    return graph.SerializeToString(deterministic=True)
