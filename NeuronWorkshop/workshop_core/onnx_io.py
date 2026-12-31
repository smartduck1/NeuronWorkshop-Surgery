"""Fixed-shape ONNX weight editing, including local external storage.

No execution provider is imported when inspecting, patching or verifying a graph.
"""
from __future__ import annotations
import math
import re
import numpy as np
from .common import (name_ok, relative, require, shape_ok, sync_file)
from .model import KINDS, Model, Slot
from .onnx_quant import TINY,configure


def _all_tensors(proto):
    if proto.DESCRIPTOR.full_name.endswith(".TensorProto"):
        yield proto
        return
    for field, value in proto.ListFields():
        if field.message_type is None:
            continue
        repeated = (field.is_repeated if hasattr(field, "is_repeated") else
                    field.label == field.LABEL_REPEATED)
        for child in (value if repeated else (value,)):
            yield from _all_tensors(child)


def _decimal(s):
    require(isinstance(s, str) and re.fullmatch("[0-9]{1,20}", s), "Bad ONNX external extent")
    return int(s)


def _external(item):
    props = {e.key: e.value for e in item.external_data}
    require(len(props) == len(item.external_data) and "location" in props and
            set(props) <= {"location", "offset", "length"},
            "Unexpected ONNX external property. Re-export data with local locations and no checksums.")
    return (relative(props["location"]), _decimal(props.get("offset","0")),
            _decimal(props["length"]) if "length" in props else None)


class Onnx(Model):
    format = "onnx"
    direct = False

    def __init__(self, path):
        super().__init__(path)
        from .onnx_proto import toolkit
        self.onnx = onnx = toolkit()
        self.graph = onnx.load(self.path, load_external_data=False)
        self.params = {item.name:item for item in self.graph.graph.initializer}
        require(len(self.params)==len(self.graph.graph.initializer), "Duplicate ONNX initializer")
        # Rewriting an external range also used by a subgraph or Constant is unsafe.
        for t in _all_tensors(self.graph):
            if t.external_data or t.data_location == onnx.TensorProto.EXTERNAL:
                require(t.name in self.params and t is self.params[t.name],
                        "Export external data only for the top-level dense initializers")
        quant_params = set()
        for node in self.graph.graph.node:
            if node.op_type in ("QuantizeLinear","DequantizeLinear"):
                quant_params.update(node.input[1:3])
            if node.op_type.startswith("QLinear"):
                quant_params.update(node.input[1:3])
                quant_params.update(node.input[4:8])
        data_types = dict(FLOAT="F32", DOUBLE="F64", FLOAT16="F16", BFLOAT16="BF16",
                          INT32="I32", INT64="I64", INT8="I8", INT16="I16", BOOL="BOOL",
                          UINT8="U8",UINT16="U16",UINT32="U32",UINT64="U64",
                          COMPLEX64="C64",COMPLEX128="C128")
        data_types.update({k:k for k in TINY})
        external = 0
        for name, tensor in self.params.items():
            name_ok(name)
            shape = shape_ok(list(tensor.dims))
            kind = data_types.get(onnx.TensorProto.DataType.Name(tensor.data_type))
            if not kind:
                require(not tensor.external_data, "Unsupported ONNX external storage type")
                # Constant strings and other opaque data remain covered by the graph comparison.
                continue
            size = ((math.prod(shape)*TINY[kind][0]+7)//8 if kind in TINY else
                    math.prod(shape) * np.dtype(KINDS[kind]).itemsize)
            if tensor.external_data:
                filename, offset, length = _external(tensor)
                require(filename != self.entry and tensor.data_location == onnx.TensorProto.EXTERNAL
                        and not tensor.raw_data and (length == size or (length is None and
                            self.add_file(filename).stat().st_size == offset + size)),
                        f"Ambiguous external range for {name}")
                external += 1
            else:
                filename,offset = self.entry,None
                require(tensor.data_location != onnx.TensorProto.EXTERNAL, "Missing external location")
                if tensor.raw_data:
                    require(len(tensor.raw_data)==size, "Bad initializer size")
            self.add(Slot(name, shape, kind, filename, offset, size,
                          "Quantization scale or zero point" if name in quant_params else ""))
        self.info = dict(external=external, ir_version=int(self.graph.ir_version),
                         opsets=[int(x.version)for x in self.graph.opset_import])
        self.validate()
        configure(self)

    def raw(self,name):
        s=self.slot(name, edit=False)
        if s.offset is not None:
            return super().raw(name)
        item=self.params[name]
        if item.raw_data:result=item.raw_data
        elif self.onnx.TensorProto.DataType.Name(item.data_type)in TINY:
            require(all(0<=v<=255 for v in item.int32_data),"Malformed packed initializer")
            result=bytes(item.int32_data)
        else:result=self.onnx.numpy_helper.to_array(item).tobytes(order="C")
        require(len(result)==s.size, f"Bad ONNX tensor size for {name}")
        return result

    def _edited_graph(self,edits):
        g=self.onnx.ModelProto()
        g.CopyFrom(self.graph)
        for item in g.graph.initializer:
            if item.name not in edits or self.slots[item.name].offset is not None:
                continue
            for key in ("float_data", "int32_data", "string_data", "int64_data",
                        "raw_data", "double_data", "uint64_data"):
                item.ClearField(key)
            item.raw_data=edits[item.name]
        return g

    def write(self,folder,edits):
        self._copy(folder,skip={self.entry})
        with (folder/self.entry).open("xb") as f:
            f.write(self._edited_graph(edits).SerializeToString(deterministic=True))
            sync_file(f)
        external={k for k in edits if self.slots[k].offset is not None}
        self._direct_write(folder,edits,external)

    def verify_container(self, other, edits):
        require(self._edited_graph(edits).SerializeToString(deterministic=True)
                == other.graph.SerializeToString(deterministic=True), "ONNX graph changed")
        self._verify_bytes(other, edits, skip={self.entry})
