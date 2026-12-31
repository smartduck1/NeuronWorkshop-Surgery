"""Coordinate-preserving edits for additional low-bit GGUF grids.

Freeze scale words and write only the requested coefficient codes. Recompute
dependent Q8_K block sums. Ternary weights keep the source byte whenever
its decoded tuple is unchanged. These grids cannot represent every update.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import require
from .model import Slot

FROZEN = (
    "Q1_0",
    "Q2_0",
    "IQ4_NL",
    "IQ4_XS",
    "TQ1_0",
    "TQ2_0",
    "NVFP4",
    "MXFP4",
    "Q8_K",
)
_IQ = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype="f",
)
_FP = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype="f")
_HEADERS = {"IQ4_NL": 2, "IQ4_XS": 8, "NVFP4": 4, "MXFP4": 1}


def _half(a):
    return a.copy().view("<f2").astype("f")


def _unpack(a, width, bits):
    x = a.reshape(len(a), -1, 1, width)
    shifts = np.arange(0, 8, bits, dtype="u1")[None, None, :, None]
    return ((x >> shifts) & ((1 << bits) - 1)).reshape(len(a), -1)


def _pack(a, width, bits):
    x = a.reshape(len(a), -1, 8 // bits, width)
    shifts = np.arange(0, 8, bits, dtype="u1")[None, None, :, None]
    return np.bitwise_or.reduce(x << shifts, axis=2).reshape(len(a), -1)


def _trits(a):
    out = []
    for start, n, r in ((0, 32, 5), (32, 16, 5), (48, 4, 4)):
        for j in range(r):
            v = (a[:, start : start + n].astype("<u2") * (3**j)) & 255
            out.append((v * 3 // 256).astype("u1"))
    return np.concatenate(out, axis=1)


def _pack3(x):
    rows = []
    for start, n, r in ((0, 32, 5), (160, 16, 5), (240, 4, 4)):
        acc = np.zeros((len(x), n), dtype="<u2")
        for j in range(r):
            acc = 3 * acc + x[:, start + n * j : start + n * (j + 1)]
        if r == 4:
            acc *= 3
        rows.append(((256 * acc + 242) // 243).astype("u1"))
    return np.concatenate(rows, axis=1)


def _scale4(kind, a):
    if kind == "IQ4_NL":
        return _half(a[:, :2])
    if kind == "IQ4_XS":
        low = _unpack(a[:, 4:8], 1, 4)
        high = a[:, 2:4].copy().view("<u2")
        shift = np.arange(0, 16, 2, dtype="<u2")
        q = low | (((high >> shift) & 3).astype("u1") << 4)
        factor = (q.astype("f") - 32) * _half(a[:, :2])
        return np.repeat(factor, 32, axis=1)
    if kind == "MXFP4":
        # Half of 2**(e - 127). Level entries are twice the nominal FP4 values.
        e = a[:, :1].astype("i4")
        return np.ldexp(np.ones(e.shape, dtype="f"), e - 128)
    byte = a[:, :4]
    require(not np.any(byte > 127), "Invalid unsigned NVFP4 scale")
    exponent = (byte >> 3).astype("i4")
    fraction = (byte & 7).astype("f") / 8
    base = np.ldexp(fraction + (exponent != 0), np.maximum(exponent, 1) - 8)
    return np.repeat(np.where(byte == 127, np.float32(0), base), 16, axis=1)


def _parts(kind, a):
    if kind in _HEADERS:
        code = _unpack(a[:, _HEADERS[kind] :], 8 if kind == "NVFP4" else 16, 4)
        return code, _scale4(kind, a), (_IQ if kind.startswith("IQ") else _FP)
    if kind == "Q8_K":
        return a[:, 4:260].view("i1"), a[:, :4].copy().view("<f4"), None
    if kind in ("Q1_0", "Q2_0"):
        code = _unpack(a[:, 2:], 1, 1 if kind == "Q1_0" else 2)
        levels = [-1, 1] if kind == "Q1_0" else [-1, 0, 1, 2]
        return code, _half(a[:, :2]), np.asarray(levels, "f")
    q = _trits(a[:, :52]) if kind == "TQ1_0" else _unpack(a[:, :64], 32, 2)
    return q, _half(a[:, -2:]), np.arange(-1, 3, dtype="f")


def _values(codes, scales, levels):
    values = (codes.astype("f") if levels is None else levels[codes]) * scales
    require(np.isfinite(values).all(), "Invalid GGUF block scale or value")
    return values


def _nearest(kind, x, scale, levels):
    code = np.divide(
        x, scale, dtype="f8", where=scale != 0, out=np.zeros_like(x, dtype="f8")
    )
    if levels is None:
        return np.clip(np.rint(code), -128, 127).astype("i1")
    if kind in ("TQ1_0", "TQ2_0"):
        levels = levels[:3]
    order = np.argsort(levels, kind="stable")
    mid = (levels[order[:-1]] + levels[order[1:]]) * 0.5
    return order[np.searchsorted(mid, code)].astype("u1")


def _store(kind, a, code, original):
    out = a.copy()
    if kind in _HEADERS:
        out[:, _HEADERS[kind] :] = _pack(code, 8 if kind == "NVFP4" else 16, 4)
    elif kind == "Q8_K":
        out[:, 4:260] = code.view("u1")
        changed = (code != original).reshape(-1, 16, 16).any(axis=-1)
        current = out[:, 260:].copy().view("<i2")
        sums = code.reshape(-1, 16, 16).sum(axis=2, dtype="<i2")
        current[changed] = sums[changed]
        out[:, 260:] = current.view("u1")
    elif kind in ("Q1_0", "Q2_0"):
        out[:, 2:] = _pack(code, 1, 1 if kind == "Q1_0" else 2)
    elif kind == "TQ2_0":
        out[:, :64] = _pack(code, 32, 2)
    else:
        new, old = _pack3(code), _pack3(original)
        out[:, :52] = np.where(new == old, a[:, :52], new)
    return out.tobytes()


@dataclass(frozen=True)
class Grid(Slot):
    """A quantized GGUF slot with immutable scales and directly addressable codes."""

    source: Path | None = None

    @property
    def editable(self):
        return self.size > 0 and not self.locked and self.kind in FROZEN

    def layout(self):
        return super().layout() | dict(
            codec="GGUF", fixed_scales=True, block_width=self.granularity()[0]
        )

    def granularity(self):
        from .gguf_io import DIMS

        return DIMS[self.kind]

    def _rows(self, raw):
        require(self.editable and len(raw) == self.size, "Invalid GGUF storage length")
        return np.frombuffer(raw, "u1").reshape(-1, self.granularity()[1])

    def decode(self, raw):
        return _values(*_parts(self.kind, self._rows(raw))).reshape(self.shape)

    def encode(self, values, previous, *, protect=False):
        require(
            values.shape == self.shape and np.isfinite(values).all(),
            "Invalid GGUF edit",
        )
        a = self._rows(previous)
        codes, scale, levels = _parts(self.kind, a)
        old = _values(codes, scale, levels)
        target = values.reshape(old.shape)
        mask = (old != target) & (scale != 0)
        if not mask.any():
            return previous
        new = codes.copy()
        new[mask] = _nearest(
            self.kind, target[mask], np.broadcast_to(scale, old.shape)[mask], levels
        )
        encoded = _store(self.kind, a, new, codes)
        self.decode(encoded)
        return encoded

    def round_point(self, index, proposals):
        require(
            self.editable and self.source is not None, "Inspect a stored GGUF block"
        )
        unit, n = self.granularity()
        tile, i = divmod(int(np.ravel_multi_index(tuple(index), self.shape)), unit)
        with self.source.open("rb") as f:
            f.seek(self.offset + tile * n)
            raw = f.read(n)
        require(len(raw) == n, "Truncated GGUF file")
        codes, scale, levels = _parts(self.kind, np.frombuffer(raw, "u1")[None, :])
        s = np.broadcast_to(scale, codes.shape)[0, i]
        expect = np.asarray(proposals, dtype="<f4")
        require(np.isfinite(expect).all(), "Nonfinite GGUF proposal")
        result = _values(_nearest(self.kind, expect, s, levels), s, levels)
        old = _values(codes, scale, levels)[0, i]
        return np.where(expect == old, old, result).astype("f8")
