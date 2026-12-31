"""Edit quantized SafeTensors without changing shared scales, zero points or layout.

Use a complete directory. The loader requires a recognized configuration and
checks the shape and type of each associated array. Coordinates on qweight are
[input, output] in GPTQ and AWQ GEMM. MLX and FP8 preserve the original axes.
A fixed grid may round, saturate or erase proposed changes. Recipe limits and
independent native replay apply after encoding.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np

from .common import as_int, require
from .model import Slot, KINDS


def _positive(kind):
    """Nonnegative finite FP8 tables including subnormal values, in code order."""
    if kind == "F8_E4M3":
        f, stop, bias = 3, 127, 7
    else:
        require(kind == "F8_E5M2", "Unknown 8-bit floating-point grid")
        f, stop, bias = 2, 124, 15
    e, m = np.divmod(np.arange(stop), 1 << f)
    a = (e != 0) + m / (1 << f)
    return np.ldexp(a, np.maximum(e, 1) - bias).astype("<f4")


def _decode_float(raw, kind):
    lut = _positive(kind)
    index = raw & 127
    require(np.max(index) < len(lut), "NaN or infinite value in FP8 storage")
    return np.where(raw > 127, -lut[index], lut[index])


def _float_codes(a, kind):
    lut = _positive(kind)
    mag = np.abs(a)
    require(
        np.isfinite(mag).all() and mag.max() <= lut[-1],
        "FP8 request is outside the finite code range",
    )
    high = np.searchsorted(lut, mag)
    low = np.maximum(0, high - 1)
    midway = 0.5 * (lut[low] + lut[high])
    chosen = np.where((mag < midway) | ((mag == midway) & ((low & 1) == 0)), low, high)
    return chosen.astype(np.uint8) | (np.signbit(a).astype(np.uint8) << 7)


# Indices of logical output channels among the eight packed AWQ nibbles.
_AWQ = (0, 4, 1, 5, 2, 6, 3, 7)


def _unpack(words, bits, *, columns=False, awq=False):
    """Decode little-endian bit streams, including fields crossing a word boundary."""
    w = words.T if columns else words
    if 8 % bits == 0:
        lanes = 32 // bits
        shift = np.arange(lanes, dtype="<u4") * bits
        if awq:
            shift = shift[list(_AWQ)]
        data = (
            ((w[:, :, None] >> shift) & ((1 << bits) - 1))
            .astype("u1")
            .reshape(len(w), -1)
        )
    else:
        stream = np.ascontiguousarray(w).view("u1")
        raw = np.unpackbits(stream, axis=1, bitorder="little").reshape(len(w), -1, bits)
        data = raw @ (1 << np.arange(bits, dtype="u1"))
    return np.ascontiguousarray(data.T) if columns else data


def _pack(codes, bits, *, columns=False, awq=False):
    data = np.ascontiguousarray(codes.T) if columns else codes
    if 8 % bits == 0:
        lanes = 32 // bits
        shift = np.arange(lanes, dtype="<u4") * bits
        if awq:
            shift = shift[list(_AWQ)]
        fields = data.reshape(len(data), -1, lanes).astype("<u4")
        words = np.bitwise_or.reduce(fields << shift, axis=2)
    else:
        stream = ((data[:, :, None] >> np.arange(bits, dtype="u1")) & 1).reshape(
            len(data), -1
        )
        words = np.packbits(stream, axis=1, bitorder="little").view("<u4")
    return (words.T if columns else words).astype("<u4", copy=False).tobytes()


@dataclass(frozen=True)
class _Source:
    path: Path
    slot: Slot

    def read(self, index):
        """Copy only selected reference scales or codes. Keep no open mapping."""
        s = self.slot
        a = np.memmap(
            self.path,
            mode="r",
            offset=s.offset,
            shape=s.shape or (1,),
            dtype=KINDS[s.kind],
        )
        try:
            value = np.array(a[index], copy=True)
        finally:
            del a
        if s.kind == "BF16":
            value = (value.astype("<u4") << 16).view("<f4")
        if s.kind == "F8_E8M0":
            require(np.max(value) < 255, "NaN in FP8 scale")
            value = np.ldexp(
                np.ones_like(value, dtype="<f4"), value.astype(np.int32) - 127
            )
        require(
            np.isfinite(value).all(), "Nonfinite quantization metadata in " + s.name
        )
        return value


@dataclass(frozen=True)
class Packed(Slot):
    """A logical matrix or expert bank backed by one fixed physical code array."""

    codec: str = ""
    bits: int = 0
    physical: tuple = ()
    group: int = 0
    block: tuple = ()
    grid: _Source | None = None
    shifts: _Source | None = None
    order: _Source | None = None
    first: int = 0
    fp: str = ""

    @property
    def editable(self):
        return self.size > 0 and not self.locked

    @property
    def input_first(self):
        return self.codec.startswith(("gptq", "awq"))

    def layout(self):
        return dict(
            super().layout(),
            codec=self.codec,
            bits=self.bits,
            physical_shape=list(self.physical),
            input_first=self.input_first,
            group_size=self.group or None,
            block=list(self.block) or None,
            frozen=[
                r.slot.name
                for r in (self.grid, self.shifts, self.order)
                if r is not None
            ],
        )

    def granularity(self):
        # Even when a row is long, end each tile at a complete logical row.
        # GPTQ spans input rows. Never split a field or a run of three words.
        rows = 32 // math.gcd(32, self.bits) if self.codec.startswith("gptq") else 1
        n = rows * self.shape[-1]
        return n, n * self.bits // 8

    def tile(self, shape, n, position):
        count = math.prod(shape)
        cols = self.shape[-1]
        require(
            position % cols == count % cols == 0 and count * self.bits == n * 8,
            "Misaligned packed weight range",
        )
        return replace(
            self,
            shape=(count // cols, cols),
            size=n,
            first=self.first + position // cols,
        )

    def _parameters(self):
        """Return per-coordinate scale and origin, in the same order as the decoded data."""
        cols = self.shape[-1]
        rows = math.prod(self.shape) // cols
        rr = np.arange(self.first, self.first + rows, dtype=np.int64)
        if self.fp:
            if not self.block:
                scale = self.grid.read(slice(None)).astype("<f4").reshape(1, 1)
            else:
                m, n, h = self.block
                layer, r = np.divmod(rr, h)
                bucket = layer * ((h + m - 1) // m) + r // m
                axes = self.grid.slot.shape[:-1]
                values = self.grid.read(np.unravel_index(bucket, axes)).astype("<f4")
                scale = values[:, np.arange(cols) // n]
            zero = 0.0
        elif self.codec == "mlx-affine":
            where = np.arange(cols) // self.group
            scale = self.grid.read(rr).astype("<f4")[:, where]
            zero = self.shifts.read(rr).astype("<f4")[:, where]
        else:
            ix = rr // self.group if self.order is None else self.order.read(rr)
            require(
                ix.min() >= 0 and ix.max() < self.grid.slot.shape[0],
                "Bad GPTQ group index",
            )
            groups, take = np.unique(ix, return_inverse=True)
            scale = self.grid.read(groups).astype("<f4")[take]
            z = self.shifts.read(groups).view("<u4")
            zero = _unpack(z, self.bits, awq=self.codec == "awq-gemm").astype("<f4")[
                take
            ]
            if self.codec == "gptq":
                zero += 1.0
        require(
            np.isfinite(scale).all() and np.all(scale != 0),
            "Nonfinite or zero group scale",
        )
        if self.codec != "mlx-affine":
            require(np.all(scale > 0), "Negative quantization scale")
        return scale, zero

    def _codes(self, raw):
        cols = self.shape[-1]
        if self.fp:
            return np.frombuffer(raw, "u1").reshape(-1, cols)
        along = self.codec.startswith("gptq")
        packed_cols = cols if along else cols * self.bits // 32
        w = np.frombuffer(raw, "<u4").reshape(-1, packed_cols)
        return _unpack(w, self.bits, columns=along, awq=self.codec == "awq-gemm")

    def _recover(self, codes, scale, z):
        if self.fp:
            a = _decode_float(codes, self.fp) * scale
        elif self.codec == "mlx-affine":
            a = codes * scale + z
        else:
            a = (codes - z) * scale
        require(np.isfinite(a).all(), "Nonfinite decoded value in " + self.name)
        return a.astype("<f4", copy=False)

    def _nearest(self, value, scale, z):
        if self.fp:
            return _float_codes(value.astype(float) / scale, self.fp)
        normalized = (
            (value.astype(float) - z) / scale
            if self.codec == "mlx-affine"
            else value.astype(float) / scale + z
        )
        return np.clip(np.rint(normalized), 0, (1 << self.bits) - 1).astype("u1")

    def decode(self, raw):
        require(self.editable and len(raw) == self.size, "Invalid packed weight data")
        return self._recover(self._codes(raw), *self._parameters()).reshape(self.shape)

    def encode(self, values, previous, *, protect=False):
        require(
            self.editable
            and values.shape == self.shape
            and len(previous) == self.size
            and np.isfinite(values).all(),
            "Invalid update for " + self.name,
        )
        scale, z = self._parameters()
        old = self._codes(previous)
        before = self._recover(old, scale, z)
        desired = values.reshape(old.shape)
        change = desired != before
        if not change.any():
            return previous
        s = np.broadcast_to(scale, old.shape)[change]
        zero = np.broadcast_to(z, old.shape)[change]
        out = old.copy()
        out[change] = self._nearest(desired[change], s, zero)
        self._recover(out, scale, z)
        raw = self._bytes(out)
        require(len(raw) == self.size, "Encoded size drift")
        return raw

    def _bytes(self, out):
        if self.fp:
            return out.tobytes()
        return _pack(
            out,
            self.bits,
            columns=self.codec.startswith("gptq"),
            awq=self.codec == "awq-gemm",
        )

    def round_point(self, index, proposals):
        """Project trial values onto this coordinate's original grid without a full repack."""
        require(len(index) == len(self.shape), "Expected one index per axis")
        i = np.ravel_multi_index(index[:-1], self.shape[:-1])
        local = replace(
            self,
            shape=(1, self.shape[-1]),
            size=self.shape[-1] * self.bits // 8,
            first=self.first + i,
        )
        scale, z = local._parameters()
        width = self.shape[-1]
        s = np.broadcast_to(scale, (1, width))[0, index[-1]]
        zero = np.broadcast_to(z, (1, width))[0, index[-1]]
        values = np.asarray(proposals, dtype="<f4")
        require(np.isfinite(values).all(), "Proposed values overflowed")
        bits = self._nearest(values, s, zero)
        return self._recover(bits, s, zero).astype(float)


@dataclass(frozen=True)
class Codebook(Packed):
    """bitsandbytes 4-bit normal/float grids with regular or compressed absmax."""

    map_ref: _Source | None = None
    table: tuple = ()
    dtype: str = "float32"
    nested_group: int = 0
    center: float = 0.0
    metadata: _Source | None = None

    def layout(self):
        d = super().layout()
        d["frozen"].extend([self.map_ref.slot.name, self.metadata.slot.name])
        return dict(
            d, compressed_scales=bool(self.nested_group), output_precision=self.dtype
        )

    def _parameters(self):
        start = self.first * self.shape[-1]
        end = start + math.prod(self.shape)
        groups = np.arange(
            start // self.group, (end - 1) // self.group + 1, dtype=np.int64
        )
        a = self.grid.read(groups)
        if self.nested_group:
            levels = self.shifts.read(groups // self.nested_group)
            lookup = self.order.read(slice(None))
            a = lookup[a] * levels + np.float32(self.center)
        require(np.isfinite(a).all(), "Invalid compressed scales")
        values = np.repeat(a, self.group)[start % self.group :][: end - start].reshape(
            -1, self.shape[-1]
        )
        return values, 0.0

    def _codes(self, raw):
        pair = np.frombuffer(raw, "u1")
        return np.stack([pair >> 4, pair & 15], 1).reshape(-1, self.shape[-1])

    def _recover(self, codes, scale, z):
        output = np.asarray(self.table, dtype="<f4")[codes] * scale
        if self.dtype == "float16":
            output = output.astype("<f2").astype("<f4")
        if self.dtype == "bfloat16":
            bits = output.view("<u4")
            bits += np.uint32(32767) + ((bits >> 16) & np.uint32(1))
            bits &= np.uint32(0xFFFF0000)
        require(np.isfinite(output).all(), "Scaled codes overflow the declared dtype")
        return output

    def _nearest(self, value, scale, z):
        values, original = np.unique(np.asarray(self.table), return_index=True)
        scaled = np.divide(
            value.astype(float),
            scale,
            where=scale != 0,
            out=np.zeros_like(value, dtype=float),
        )
        require(
            not np.any((scale == 0) & (value != 0)),
            "No nonzero value fits a frozen group with zero scale",
        )
        boundaries = (values[1:] + values[:-1]) * 0.5
        return original[np.searchsorted(boundaries, scaled)].astype("u1")

    def _bytes(self, out):
        data = out.reshape(-1, 2)
        return ((data[:, 0] << 4) | data[:, 1]).tobytes()


def _bnb(model, s, cfg, key, fmt):
    import json
    from .common import loads, keys, number

    require(
        fmt in ("nf4", "fp4")
        and cfg.get("bnb_4bit_quant_type", fmt) == fmt
        and cfg.get("load_in_4bit", True) is True
        and not cfg.get("load_in_8bit"),
        "Select the declared bitsandbytes 4-bit format",
    )
    require(
        s.kind == "U8"
        and s.size > 0
        and (len(s.shape) == 1 or len(s.shape) == 2 and min(s.shape) == 1),
        "Expected a byte stream of paired 4-bit codes",
    )
    require(model.slots[key].size <= 4096, "Oversized quantization record")
    metadata = _owned(model, key, ("U8",))
    try:
        info = loads(model.raw(key))
    except (UnicodeError, json.JSONDecodeError) as e:
        raise ValueError("Invalid bitsandbytes record") from e
    keys(
        info,
        ["quant_type", "blocksize", "dtype", "shape"],
        ["nested_offset", "nested_blocksize", "nested_dtype"],
    )
    require(
        info["quant_type"] == fmt
        and info["dtype"] in ("float32", "float16", "bfloat16"),
        "Bad codebook type or precision",
    )
    group = as_int(info["blocksize"], "block size", 1)
    shape = info["shape"]
    require(
        type(shape) is list
        and len(shape) == 2
        and all(type(n) is int and n > 0 for n in shape)
        and math.prod(shape) == s.size * 2
        and shape[-1] % 2 == 0
        and group in (32, 64, 128, 256, 512, 1024, 2048, 4096),
        "Unsupported quantized shape or block size",
    )
    shape = tuple(shape)
    groups = (math.prod(shape) + group - 1) // group
    ref = _owned(model, s.name + ".quant_map", ("F32",), shape=(16,))
    table = ref.read(slice(None))
    # Native backends may implement the standard table directly. Never interpret
    # a different grid as a known codebook with a silently different meaning.
    if fmt == "nf4":
        reference = np.array(
            [
                -1.0,
                -0.6961928,
                -0.52507305,
                -0.39491749,
                -0.28444138,
                -0.18477343,
                -0.09105004,
                0.0,
                0.07958030,
                0.16093020,
                0.2461123,
                0.33791524,
                0.44070983,
                0.562617,
                0.72295684,
                1.0,
            ]
        )
    else:
        positive = np.array([0, 1.0 / 192, 2.0 / 3, 1.0, 1.0 / 3, 0.5, 1.0 / 6, 0.25])
        reference = np.r_[positive, -positive]
    require(
        np.allclose(table, reference, rtol=0.0, atol=6.0e-8),
        "Unrecognized codebook values",
    )
    nested = "nested_offset" in info
    require(
        cfg.get("bnb_4bit_use_double_quant", nested) is nested,
        "Scale compression differs from the model configuration",
    )
    center = 0.0
    nested_group = 0
    shifts = order = None
    if nested:
        center = number(info["nested_offset"])
        nested_group = as_int(info.get("nested_blocksize"), "scale block size", 1)
        require(
            info.get("nested_dtype") == "float32", "Expected float32 scale expansion"
        )
        count = (groups + nested_group - 1) // nested_group
        shifts = _owned(model, s.name + ".nested_absmax", ("F32",), shape=(count,))
        order = _owned(model, s.name + ".nested_quant_map", ("F32",), shape=(256,))
    else:
        require(
            "nested_blocksize" not in info
            and "nested_dtype" not in info
            and not any(
                s.name + "." + a in model.slots
                for a in ("nested_absmax", "nested_quant_map")
            ),
            "Unexpected compressed statistics",
        )
    grid = _owned(
        model, s.name + ".absmax", ("U8",) if nested else ("F32",), shape=(groups,)
    )
    slot = Codebook(
        s.name,
        shape,
        "BNB-" + fmt.upper(),
        s.file,
        s.offset,
        s.size,
        s.locked,
        codec="bnb-" + fmt,
        bits=4,
        physical=s.shape,
        group=group,
        grid=grid,
        shifts=shifts,
        order=order,
        map_ref=ref,
        table=tuple(table.tolist()),
        dtype=info["dtype"],
        nested_group=nested_group,
        center=center,
        metadata=metadata,
    )
    model.slots[s.name] = slot
    return slot


_STORAGE = ("I32", "U32")
_PRECISION = ("F32", "F16", "BF16")
_FP8 = ("F8_E4M3", "F8_E5M2")


def _owned(model, name, kinds, *, shape=None):
    s = model.slots.get(name)
    require(
        s is not None and s.kind in kinds and s.size and s.offset is not None,
        "Missing or incompatible quantization auxiliary " + name,
    )
    if shape is not None:
        require(s.shape == shape, "Mismatched quantization shape for " + name)
    model.slots[name] = replace(s, locked="Fixed metadata for packed weights")
    return _Source(model.files[s.file], s)


def _attach(model, s, codec, bits, shape, *, grid, **kw):
    require(
        len(shape) >= 2 and min(shape) > 0 and math.prod(shape) * bits == s.size * 8,
        "Logical and physical counts disagree for " + s.name,
    )
    new = Packed(
        s.name,
        tuple(shape),
        codec.upper() + "-" + str(bits),
        s.file,
        s.offset,
        s.size,
        s.locked,
        codec=codec,
        bits=bits,
        physical=s.shape,
        grid=grid,
        **kw,
    )
    model.slots[s.name] = new
    return new


def _suffix(name, part):
    return name == part or name.endswith("." + part)


def _gptq(model, s, prefix, cfg, method):
    require(
        s.kind in _STORAGE and len(s.shape) == 2 and s.size,
        "Expected a packed 32-bit qweight matrix",
    )
    bits = as_int(cfg.get("bits"), "bit width", 1, 8)
    group = as_int(cfg.get("group_size"), "group size", -1)
    require(group, "Invalid group size")
    require(
        cfg.get("pack_dtype", "int32") in (None, "int32", "torch.int32", "uint32"),
        "Only 32-bit storage words are supported",
    )
    if method == "awq":
        require(
            bits == 4
            and str(cfg.get("version", "")).lower() == "gemm"
            and cfg.get("zero_point", True) is True
            and prefix + "g_idx" not in model.slots,
            "Select the 4-bit AutoAWQ GEMM layout with zero points",
        )
        require(
            str(cfg.get("backend", "autoawq")).lower() in ("autoawq", "awq", "auto"),
            "Unknown AWQ backend format",
        )
        rows, cols = s.shape[0], s.shape[1] * 8
        codec = "awq-gemm"
    else:
        codec = cfg.get("checkpoint_format", cfg.get("format", "gptq"))
        require(
            cfg.get("format", codec) == codec
            and codec in ("gptq", "gptq_v2")
            and not cfg.get("is_marlin_format")
            and not cfg.get("use_exllama_format")
            and not cfg.get("dynamic"),
            "Use one uniform GPTQ or GPTQ_v2 packing layout",
        )
        require(
            bits in (2, 3, 4, 8) and (s.shape[0] * 32) % bits == 0,
            "Invalid GPTQ packing extent",
        )
        rows, cols = s.shape[0] * 32 // bits, s.shape[1]
    if group == -1:
        group = rows
    groups = (rows + group - 1) // group
    require((cols * bits) % 32 == 0, "Partial output packing groups are unsupported")
    grid = _owned(model, prefix + "scales", _PRECISION, shape=(groups, cols))
    shifts = _owned(
        model, prefix + "qzeros", _STORAGE, shape=(groups, cols * bits // 32)
    )
    order = None
    if prefix + "g_idx" in model.slots:
        order = _owned(model, prefix + "g_idx", _STORAGE, shape=(rows,))
    elif method == "gptq":
        require(
            not cfg.get("desc_act") or groups == 1,
            "Activation-ordered GPTQ requires a group index",
        )
    return _attach(
        model,
        s,
        codec,
        bits,
        (rows, cols),
        grid=grid,
        shifts=shifts,
        order=order,
        group=group,
    )


def _mlx(model, s, prefix, cfg):
    opts = cfg.get(prefix.rstrip("."), cfg)
    require(
        type(opts) is dict and opts.get("mode", cfg.get("mode", "affine")) == "affine",
        "Only MLX affine weights have a supported scale and bias layout",
    )
    bits = as_int(opts.get("bits", cfg.get("bits")), "bit width", 1, 8)
    group = as_int(opts.get("group_size", cfg.get("group_size")), "group size", 1)
    require(
        s.kind == "U32"
        and len(s.shape) == 2
        and s.size
        and bits in (2, 3, 4, 5, 6, 8)
        and group in (32, 64, 128),
        "Expected a standard MLX affine uint32 matrix",
    )
    rows, packed = s.shape
    require(
        packed * 32 % (bits * group) == 0,
        "MLX weight width is not aligned to a complete group",
    )
    cols = packed * 32 // bits
    shape = (rows, cols // group)
    grid = _owned(model, prefix + "scales", _PRECISION, shape=shape)
    shifts = _owned(model, prefix + "biases", _PRECISION, shape=shape)
    return _attach(
        model,
        s,
        "mlx-affine",
        bits,
        (rows, cols),
        group=group,
        grid=grid,
        shifts=shifts,
    )


def _fp8(model, s, cfg):
    require(
        s.kind in _FP8 and len(s.shape) >= 2 and s.size,
        "Expected a floating-point 8-bit matrix",
    )
    layout = cfg.get("weight_block_size", [128, 128])
    inv = s.name + "_scale_inv"
    scale = _owned(model, inv, _PRECISION + ("F8_E8M0",))
    block = ()
    if layout is None:
        require(math.prod(scale.slot.shape) == 1, "The FP8 scale is not a scalar")
    else:
        require(
            type(layout) is list and len(layout) == 2,
            "Supply the FP8 row and column block sizes",
        )
        h, w = s.shape[-2:]
        m, n = (as_int(a, "block size", 1) for a in layout)
        expected = (*s.shape[:-2], (h + m - 1) // m, (w + n - 1) // n)
        require(
            scale.slot.shape == expected,
            "The scale layout does not match the FP8 block size",
        )
        block = (m, n, h)
    return _attach(
        model,
        s,
        "fp8-block" if block else "fp8-tensor",
        8,
        s.shape,
        grid=scale,
        block=block,
        fp=s.kind,
    )


def lock_auxiliaries(model):
    """A loose file or absent group configuration cannot define a complete quantization grid."""
    note = "Open a complete directory with the correct quantization configuration"
    for name, s in list(model.slots.items()):
        if isinstance(s, Packed):
            continue
        if (
            any(
                _suffix(name, tag)
                for tag in (
                    "weight.absmax",
                    "weight.quant_map",
                    "weight.nested_absmax",
                    "weight.nested_quant_map",
                )
            )
            and not s.locked
        ):
            model.slots[name] = replace(s, locked=note)
        if (
            s.kind in _FP8
            or _suffix(name, "weight_scale_inv")
            or _suffix(name, "qweight")
            or (s.kind == "U32" and _suffix(name, "weight"))
        ):
            model.slots[name] = replace(s, locked=note)
        if _suffix(name, "qweight") or (s.kind == "U32" and _suffix(name, "weight")):
            tail = "qweight" if _suffix(name, "qweight") else "weight"
            for k in ("scales", "biases", "g_idx", "qzeros"):
                other = name[: -len(tail)] + k
                slot = model.slots.get(other)
                if slot is not None and not slot.locked:
                    model.slots[other] = replace(slot, locked=note)


def configure(model, config):
    """Recognize a complete SafeTensors deployment and freeze the control arrays."""
    cfg = config.get("quantization_config") or config.get("quantization")
    marker = ".quant_state.bitsandbytes__"
    codebooks = [name for name in model.slots if marker in name]
    if not cfg and codebooks:
        cfg = dict(quant_method="bitsandbytes")
    if not cfg:
        lock_auxiliaries(model)
        return
    require(type(cfg) is dict, "Expected a quantization configuration")
    method = cfg.get("quant_method")
    if (
        method is None
        and "bits" in cfg
        and "group_size" in cfg
        and cfg == config.get("quantization")
    ):
        method = "mlx"
    require(
        method in ("gptq", "awq", "mlx", "fp8", "bitsandbytes"),
        "Unknown quantization scheme. Use a native mirror or a structural project.",
    )
    if config.get("quantization") and config.get("quantization_config"):
        alias = config["quantization"]
        require(
            type(alias) is dict
            and all(cfg.get(k) == v for k, v in alias.items() if k != "quant_method")
            and alias.get("quant_method", method) == method,
            "Conflicting quantization settings",
        )
    packed = []
    require(not codebooks or method == "bitsandbytes", "Mixed incompatible codebooks")
    for key in codebooks:
        weight, fmt = key.rsplit(marker, 1)
        require(
            weight in model.slots and not isinstance(model.slots[weight], Packed),
            "Missing or repeated quantized data for " + key,
        )
        packed.append(_bnb(model, model.slots[weight], cfg, key, fmt))
    for name, s in list(model.slots.items()):
        if method in ("gptq", "awq") and _suffix(name, "qweight"):
            packed.append(_gptq(model, s, name[:-7], cfg, method))
        elif method == "mlx" and _suffix(name, "weight") and s.kind == "U32":
            packed.append(_mlx(model, s, name[:-6], cfg))
        elif method == "fp8" and s.kind in _FP8:
            packed.append(_fp8(model, s, cfg))
    require(packed, "No recognized packed weights for the declared configuration")
    model.info["packing"] = dict(
        method=method,
        matrices=len(packed),
        layouts=sorted({p.kind for p in packed}),
        policy="Keep the original scales and zero points. Recheck native output after rounding.",
    )
    lock_auxiliaries(model)
