"""Decode and edit ONNX constants on their existing integer grids.

A weight must have a single interpretation across all uses. Parameter,
override and control arrays stay locked. When two uses disagree or include
an opaque branch, leave the original byte tensor read-only. This module
never changes model nodes or adds a dequantizer to the graph.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace, field
import math
import numpy as np

from .model import KINDS, Slot
from .common import require, sha


TINY = {"INT4": (4, True), "UINT4": (4, False), "INT2": (2, True), "UINT2": (2, False)}
INTEGER = {
    **TINY,
    "I8": (8, True),
    "U8": (8, False),
    "I16": (16, True),
    "U16": (16, False),
}
_BASE = ("", "ai.onnx")
_MS = "com.microsoft"


def _indices(raw, width, count, signed):
    if width >= 8:
        return np.frombuffer(raw, ("<i" if signed else "<u") + str(width // 8))
    offsets = np.arange(0, 8, width, dtype=np.uint8)
    data = np.frombuffer(raw, "u1")[:, None]
    values = ((data >> offsets) & ((1 << width) - 1)).reshape(-1)[:count]
    if signed:
        flip = 1 << (width - 1)
        values = (values ^ flip).astype(np.int16) - flip
    return values


def _pack(values, old, width, signed):
    if width >= 8:
        return values.astype(("<i" if signed else "<u") + str(width // 8)).tobytes()
    pack = 8 // width
    mask = (1 << width) - 1
    fields = (values.astype(np.int32) & mask).astype("u1")
    remainder = len(values) % pack
    if remainder:
        fields = np.pad(fields, (0, pack - remainder))
    encoded = np.bitwise_or.reduce(
        fields.reshape(-1, pack) << np.arange(0, 8, width, dtype="u1"), axis=1
    )
    if remainder:
        # High padding bits can be nonzero and are part of exact byte recovery.
        encoded[-1] |= old[-1] & (255 << int(width * remainder))
    return encoded.tobytes()


def _cast(a, kind):
    y = a.astype("<f4")
    if kind == "F16":
        y = y.astype("<f2").astype("<f4")
    if kind == "BF16":
        u = y.view("<u4")
        u += np.uint32(32767) + ((u >> 16) & np.uint32(1))
        u &= np.uint32(0xFFFF0000)
    require(np.isfinite(y).all(), "Non-finite dequantized weight")
    return y


@dataclass(frozen=True)
class Grid(Slot):
    """Multiple dimensions and stored row padding. Coordinates always refer to decoded values."""

    codec: str = ""
    grid: np.ndarray = field(default=None, compare=False, repr=False)
    origin: np.ndarray = field(default=None, compare=False, repr=False)
    locked_names: tuple = ()
    tensor: tuple = ()
    physical: tuple = ()
    bits: int = 8
    signed: bool = True
    axis: int = 0
    group: int = 0
    position: int = 0
    row_bytes: int = 0
    output_kind: str = "F32"
    input_first: bool = False

    @property
    def editable(self):
        return self.size > 0 and not self.locked

    def layout(self):
        q = dict(
            codec=self.codec,
            output=self.output_kind,
            bits=self.bits,
            signed=self.signed,
            axis=self.axis,
            channels=int(self.grid.size),
            group_size=self.group or None,
            physical_shape=list(self.physical),
            input_first=self.input_first,
            frozen=list(self.locked_names),
            scales=sha(self.grid.tobytes()),
            origins=sha(self.origin.tobytes()),
        )
        return dict(super().layout(), **q)

    def granularity(self):
        if self.row_bytes:
            return self.tensor[-1], self.row_bytes
        pack = max(1, 8 // self.bits)
        total = math.prod(self.shape)
        if total % pack:
            return total, self.size
        return pack, max(1, self.bits // 8)

    def tile(self, shape, size, position):
        return replace(self, shape=shape, size=size, position=position)

    def _parameters(self, where):
        if self.grid.size == 1:
            return self.grid[0], self.origin[0]
        stride = math.prod(self.tensor[self.axis + 1 :])
        length = self.tensor[self.axis]
        axis = (where // stride) % length
        if self.group:
            row = where // (length * stride)
            groups = (length + self.group - 1) // self.group
            index = (row * groups + axis // self.group) * stride + where % stride
        else:
            index = axis
        return self.grid[index], self.origin[index]

    def _codes(self, raw):
        if self.row_bytes:
            columns = self.tensor[-1]
            actual = self.row_bytes * 8 // self.bits
            values = _indices(raw, self.bits, len(raw) * 8 // self.bits, self.signed)
            return values.reshape(-1, actual)[:, :columns].flatten()
        return _indices(raw, self.bits, math.prod(self.shape), self.signed)

    def _nearest(self, x, scale, offset):
        require(np.isfinite(x).all(), "Nonfinite proposal")
        values = np.rint(x.astype(float) / scale.astype(float)) + offset
        low = -(1 << (self.bits - 1)) if self.signed else 0
        require(
            values.min() >= low and values.max() < low + (1 << self.bits),
            "The requested value exceeds the frozen quantization range",
        )
        return values

    def decode(self, raw):
        require(self.editable and len(raw) == self.size, "Bad quantized payload")
        v = self._codes(raw).astype("<f4")
        scale, z = self._parameters(np.arange(len(v), dtype=np.int64) + self.position)
        return _cast((v - z) * scale, self.output_kind).reshape(self.shape)

    def encode(self, values, previous, *, protect=False):
        require(
            self.editable and values.shape == self.shape and np.isfinite(values).all(),
            "Expected finite weights of the original shape",
        )
        scale, z = self._parameters(
            np.arange(values.size, dtype=np.int64) + self.position
        )
        old = self._codes(previous)
        raw = _cast((old.astype("<f4") - z) * scale, self.output_kind)
        new = values.ravel()
        mask = raw != new
        if not mask.any():
            return previous
        chosen = self._nearest(
            new[mask],
            np.broadcast_to(scale, new.shape)[mask],
            np.broadcast_to(z, new.shape)[mask],
        )
        data = old.copy()
        data[mask] = chosen
        if self.row_bytes:
            width = self.row_bytes * 8 // self.bits
            full = _indices(
                previous, self.bits, len(previous) * 8 // self.bits, self.signed
            ).copy()
            full.reshape(-1, width)[:, : self.tensor[-1]] = data.reshape(
                -1, self.tensor[-1]
            )
            data = full
        result = _pack(data, previous, self.bits, self.signed)
        require(len(result) == self.size, "Packed extent changed")
        self.decode(result)
        return result

    def round_point(self, index, proposals):
        scale, z = self._parameters(np.ravel_multi_index(index, self.tensor))
        c = self._nearest(np.asarray(proposals, dtype="<f4"), scale, z)
        return _cast((c.astype("<f4") - z) * scale, self.output_kind).astype(float)


def _attr(node, key, default):
    return next((int(a.i) for a in node.attribute if a.name == key), default)


def _input(node, n):
    return node.input[n] if len(node.input) > n else ""


def _read(model, name):
    s = model.slots.get(name)
    require(s and s.size, "Missing a fixed scale or zero point")
    data = model.raw(name)
    if s.kind in INTEGER:
        bits, signed = INTEGER[s.kind]
        a = _indices(data, bits, math.prod(s.shape), signed)
    else:
        require(s.kind in ("F32", "F16", "BF16"), "Unsupported scale precision")
        a = np.frombuffer(data, KINDS[s.kind])
        if s.kind == "BF16":
            a = (a.astype("<u4") << 16).view("<f4")
    return a.reshape(s.shape)


def _parameters(model, spec):
    typename, wname, sname, zname, axis, group, dtype, input_first = spec
    s = model.slots[wname]
    require(s.kind in INTEGER and s.size and s.shape, "Choose an encoded array")
    require(
        sname in model.slots and model.slots[sname].kind in ("F32", "F16", "BF16"),
        "Missing a fixed floating scale",
    )
    k = model.slots[sname].kind
    dst = {0: k, 1: "F32", 10: "F16", 16: "BF16"}.get(dtype)
    require(dst is not None, "Unsupported dequantized output type")
    grid = _read(model, sname)
    if zname:
        require(
            zname in model.slots and model.slots[zname].kind == s.kind,
            "Unexpected zero point type",
        )
        z = _read(model, zname)
        require(
            grid.shape == z.shape or grid.size == z.size == 1,
            "Scale and origin shapes differ",
        )
    else:
        z = np.zeros_like(grid)
    require(group >= 0, "Negative quantization block size")
    if grid.size == 1 and not group:
        axis = 0
    else:
        require(-len(s.shape) <= axis < len(s.shape), "Invalid quantization axis")
        axis %= len(s.shape)
        if group:
            wanted = list(s.shape)
            wanted[axis] = (wanted[axis] + group - 1) // group
            require(grid.shape == tuple(wanted), "Invalid per-block quantization grid")
        else:
            correct = grid.ndim == 1
            if typename in (
                "QLinearMatMul",
                "MatMulInteger",
                "MatMulIntegerToFloat",
                "DynamicQuantizeMatMul",
            ):
                correct |= grid.ndim == 2 and grid.shape[1 - axis] == 1
            require(
                correct and grid.size == s.shape[axis],
                "Scale count and channel width differ",
            )
    bits, signed = INTEGER[s.kind]
    return _grid(
        s,
        typename,
        s.shape,
        bits,
        signed,
        grid,
        z,
        sname,
        zname,
        axis,
        group,
        dst,
        input_first,
    )


def _grid(
    s,
    codec,
    shape,
    bits,
    signed,
    scale,
    origin,
    sname,
    zname,
    axis,
    group,
    dst,
    input_first,
    row_bytes=0,
):
    a = scale.astype("<f4").reshape(-1)
    b = origin.astype("<f4").reshape(-1)
    require(
        a.size == b.size
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and (a > 0).all(),
        "Invalid scale or zero point",
    )
    a.flags.writeable = b.flags.writeable = False
    return Grid(
        s.name,
        shape,
        "ONNX_" + ("I" if signed else "U") + str(bits),
        s.file,
        s.offset,
        s.size,
        codec=codec,
        grid=a,
        origin=b,
        locked_names=(sname, zname) if zname else (sname,),
        tensor=shape,
        physical=s.shape,
        bits=bits,
        signed=signed,
        axis=axis,
        group=group,
        row_bytes=row_bytes,
        output_kind=dst,
        input_first=input_first,
    )


def _nbits(model, node):
    key = _input(node, 1)
    s = model.slots[key]
    rows = _attr(node, "N", 0)
    columns = _attr(node, "K", 0)
    bits = _attr(node, "bits", 4)
    block = _attr(node, "block_size", 0)
    require(
        s.kind == "U8"
        and bits in (2, 4, 8)
        and rows > 0
        and columns > 0
        and block >= 16
        and block & (block - 1) == 0
        and not _input(node, 4)
        and not _attr(node, "weight_prepacked", 0),
        "Choose a standard, unpacked MatMulNBits grid with no group remapping",
    )
    groups = (columns + block - 1) // block
    width = block * bits // 8
    require(
        s.shape == (rows, groups, width),
        "MatMulNBits storage shape does not match its attributes",
    )
    scale, zero = _input(node, 2), _input(node, 3)
    require(
        scale in model.slots and model.slots[scale].kind in ("F32", "F16", "BF16"),
        "Missing scales",
    )
    a = _read(model, scale)
    require(
        a.shape in ((rows, groups), (rows * groups,)), "Invalid MatMulNBits scale shape"
    )
    if zero:
        z = _read(model, zero)
        if model.slots[zero].kind == "U8":
            zero_width = (groups * bits + 7) // 8
            require(
                z.shape in ((rows, zero_width), (rows * zero_width,)),
                "Invalid packed zero point count",
            )
            raw = _indices(z.tobytes(), bits, z.size * 8 // bits, False)
            z = raw.reshape(rows, -1)[:, :groups]
        else:
            require(
                model.slots[zero].kind == model.slots[scale].kind
                and z.shape == a.shape
                and np.all(z == np.rint(z))
                and z.min() >= 0
                and z.max() < (1 << bits),
                "Unknown zero-point representation",
            )
    else:
        z = np.full_like(a, 1 << (bits - 1))
    return _grid(
        s,
        "MatMulNBits",
        (rows, columns),
        bits,
        False,
        a,
        z,
        scale,
        zero,
        1,
        block,
        "F32",
        False,
        row_bytes=groups * width,
    )


def _plain(node, op):
    return node is not None and node.op_type == op and node.domain in _BASE


def _dynamic(node, definitions, uses):
    """Recognize the standard dynamic input → integer dot → float rescaling subgraph."""

    def follow(n, expected):
        if n is None or len(n.output) != 1:
            return None
        steps = uses.get(n.output[0], [])
        if len(steps) == 1 and _plain(steps[0][0], expected):
            return steps[0][0]

    a = definitions.get(_input(node, 0))
    if not _plain(a, "DynamicQuantizeLinear") or len(a.output) != 3:
        return ""
    if a.output[2] != _input(node, 2) or a.output[0] != _input(node, 0):
        return ""
    cast = follow(node, "Cast")
    final = follow(cast, "Mul")
    if final is None or _attr(cast, "to", -1) != 1:
        return ""
    factor = next((k for k in final.input if k != cast.output[0]), "")
    scales = definitions.get(factor)
    if not _plain(scales, "Mul") or a.output[1] not in scales.input:
        return ""
    return next((k for k in scales.input if k != a.output[1]), "")


def _discovery(model):
    g = model.graph.graph
    definitions = {}
    uses = defaultdict(list)
    control = set()
    public = {x.name for x in (*g.input, *g.output)}
    for node in g.node:
        for k in node.output:
            if k:
                definitions[k] = node
        for i, k in enumerate(node.input):
            if k:
                uses[k].append((node, i))
        for attr in node.attribute:
            # Subgraphs can refer to top-level constants without an explicit parent input.
            todo = list(attr.graphs)
            if attr.HasField("g"):
                todo.append(attr.g)
            while todo:
                nested = todo.pop()
                for op in nested.node:
                    public.update(op.input)
                    for a in op.attribute:
                        todo.extend(a.graphs)
                        if a.HasField("g"):
                            todo.append(a.g)
    specs = defaultdict(list)

    def add(node, wi, si, zi, axis, *, block=0, dtype=0, first=False):
        w, z = _input(node, wi), _input(node, zi)
        a = _input(node, si) if type(si) is int else si
        control.update((a, z))
        if w in model.slots:
            specs[w].append((node.op_type, w, a, z, axis, block, dtype, first))

    for node in g.node:
        op = node.op_type
        if node.domain in _BASE:
            if op == "QuantizeLinear":
                control.update(node.input[1:3])
            elif op == "DequantizeLinear":
                # A standalone dense path can use a B input to MatMul directly.
                readers = uses.get(_output(node), [])
                flipped = bool(
                    readers
                    and all(
                        i == 1 and _plain(reader, "MatMul") for reader, i in readers
                    )
                )
                add(
                    node,
                    0,
                    1,
                    2,
                    _attr(node, "axis", 1),
                    block=_attr(node, "block_size", 0),
                    dtype=_attr(node, "output_dtype", 0),
                    first=flipped,
                )
            elif op == "QLinearConv":
                add(node, 3, 4, 5, 0)
                control.update(node.input[1:3])
                control.update(node.input[6:8])
            elif op == "QLinearMatMul":
                add(node, 0, 1, 2, 0)
                add(node, 3, 4, 5, 1, first=True)
                control.update(node.input[6:8])
            elif op == "MatMulInteger":
                control.update(node.input[2:4])
                dynamic = _dynamic(node, definitions, uses)
                if dynamic:
                    add(node, 1, dynamic, 3, 1, first=True)
        elif node.domain == _MS:
            if op == "DynamicQuantizeMatMul":
                add(node, 1, 2, 3, 1, first=True)
            elif op == "MatMulIntegerToFloat":
                control.update(node.input[2:6])
                add(node, 1, 3, 5, 1, first=True)
            elif op == "MatMulNBits":
                control.update(node.input[2:5])
                key = _input(node, 1)
                if key in model.slots:
                    specs[key].append(node)
    return public, control, uses, specs


def _output(node):
    return node.output[0] if node.output else ""


def configure(model):
    """Resolve only statically interpretable grids. Lock every recognized scale and zero point."""
    public, control, uses, specs = _discovery(model)
    for k in control & model.slots.keys():
        model.slots[k] = replace(
            model.slots[k], locked="Quantization scale, group or zero point"
        )
    available = 0
    layouts = set()
    for key, options in specs.items():
        slot = model.slots[key]
        if key in control or slot.kind not in INTEGER or slot.locked:
            continue
        try:
            require(
                key not in public,
                "A graph port or subgraph can directly access this weight",
            )
            require(
                len(uses[key]) == len(options),
                "This initializer has another, nonquantized use",
            )
            first = None
            for spec in options:
                candidate = (
                    _parameters(model, spec)
                    if type(spec) is tuple
                    else _nbits(model, spec)
                )
                require(
                    not public.intersection(candidate.locked_names),
                    "A runtime input can override a scale or origin",
                )
                require(
                    first is None or first.layout() == candidate.layout(),
                    "This initializer has conflicting uses",
                )
                first = candidate
            model.slots[key] = first
            available += 1
            layouts.add(first.codec)
        except (ValueError, OverflowError) as exc:
            model.slots[key] = replace(
                slot, locked="Quantization unavailable. " + str(exc)
            )
    if specs:
        model.info["quantization"] = dict(
            editable=available, recognized=len(specs), operators=sorted(layouts)
        )
