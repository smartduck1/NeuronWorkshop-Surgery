"""Edit Strata's stored coordinates while retaining the original block scales and codebooks.

The coefficients are in storage order. A runtime can apply additional basis
transforms and smoothing. These routines never assume a model's forward graph.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .common import require
from .model import Slot
from .packed import _decode_float

CODES = {**{i: f"S{i}_K" for i in (2, 3, 4, 5, 6, 8)}, 7: "S2_E8P", 15: "SF4"}
BITS = {x: i for i, x in CODES.items() if i != 15}
SIZES = {name: (6 + 32 * (2 if b == 7 else b)) for name, b in BITS.items()}
MAG = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="f")
SF4_LEVELS = np.concatenate([MAG, -MAG])


def _read(path, begin, length):
    with path.open("rb") as f:
        f.seek(begin)
        data = f.read(length)
        require(len(data) == length, "Truncated Strata scale or code")
        return data


def _fields(p, bits):
    shifts = np.arange(0, 8, bits, dtype="u1")
    return np.ascontiguousarray(
        ((p[:, :, None] >> shifts) & ((1 << bits) - 1)).reshape(len(p), -1)
    )


def _words(p, bits):
    shifts = np.arange(0, 8, bits, dtype="u1")
    groups = p.reshape(len(p), -1, len(shifts)) & ((1 << bits) - 1)
    return np.bitwise_or.reduce(groups << shifts, axis=2)


def _scale(raw, kind):
    block = np.frombuffer(raw, "u1").reshape(-1, SIZES[kind])
    # The multiplication by the rounded reciprocal matters for half-precision ties.
    global_factor = block[:, :2].copy().view("<f2").astype("<f4")
    subgroup = block[:, 2:6].astype("<f4") * np.float32(1.0 / 255.0)
    unit = global_factor * subgroup
    require(np.isfinite(unit).all(), "Nonfinite Strata superblock scale")
    return block, unit


def _unpack(block, kind):
    payload = block[:, 6:]
    bits = BITS[kind]
    if bits == 8:
        return payload.view("i1")
    require(bits != 7, "Use the vector codebook for S2_E8P")
    width = 2 if bits <= 3 else 4
    base = _fields(payload[:, : 32 * width], width)
    if bits > width:
        base |= _fields(payload[:, 32 * width :], bits - width) << width
    return base


def _pack(block, kind, codes):
    updated = block.copy()
    bits = BITS[kind]
    if bits == 8:
        updated[:, 6:] = codes.astype("i1").view("u1")
    else:
        width = 2 if bits <= 3 else 4
        updated[:, 6 : 6 + 32 * width] = _words(codes, width)
        if bits > width:
            updated[:, 6 + 32 * width :] = _words(codes >> width, bits - width)
    return updated.tobytes()


def _table(raw):
    require(
        type(raw) is bytes and len(raw) == 2048,
        "A complete matched S2_E8P codebook is required",
    )
    return np.frombuffer(raw, "u1").reshape(256, 8)


def _levels(block, kind, table):
    if kind == "S2_E8P":
        values = _table(table)[block[:, 6::2]].astype("f").reshape(-1, 256)
        signs = _fields(block[:, 7::2], 1).astype("f")
        return values * (1 - 2 * signs)
    codes = _unpack(block, kind).astype("f")
    return (
        codes if kind == "S8_K" else codes - np.float32(((1 << BITS[kind]) - 1) * 0.5)
    )


def decode_blocks(raw, kind, table=b""):
    """Decode complete 256-value superblocks for a codec self-test or storage inspection."""
    require(
        kind in SIZES and len(raw) > 0 and len(raw) % SIZES[kind] == 0,
        "Invalid Strata block extent",
    )
    block, scale = _scale(raw, kind)
    result = _levels(block, kind, table).reshape(-1, 4, 64) * scale[:, :, None]
    require(np.isfinite(result).all(), "Strata decode produced invalid values")
    return result.reshape(-1)


def _vectors(block, unit, table, desired, mask):
    # Select a vector jointly. Components outside the edit must retain their exact
    # magnitude and sign. Prefer the original code in equal-error cases.
    choices = _table(table).astype(np.float64)
    updates = block.copy()
    ids = block[:, 6::2].ravel()
    signs = _fields(block[:, 7::2], 1).reshape(-1, 8)
    active = mask.reshape(-1, 8)
    rows = np.flatnonzero(active.any(axis=1))
    replacement = ids.copy()
    direction = signs.copy()
    for i in range(0, len(rows), 512):
        r = rows[i : i + 512]
        scale = unit.ravel()[r // 8, None].astype(np.float64)
        proposed = desired.reshape(-1, 8)[r].astype(np.float64)
        old = choices[ids[r]]
        fixed = ~active[r]
        # Compare in stored units. No division by zero or unbounded scale ratios.
        candidates = choices[None, :, :] * np.abs(scale[:, None, :])
        distance = ((candidates - np.abs(proposed[:, None, :])) ** 2).sum(axis=2)
        allowed = np.all(
            (choices[None, :, :] == old[:, None, :]) | ~fixed[:, None, :], axis=2
        )
        distance[~allowed] = np.inf
        selected = np.argmin(distance, axis=1)
        same = (
            distance[np.arange(len(r)), ids[r]] == distance[np.arange(len(r)), selected]
        )
        replacement[r] = np.where(same, ids[r], selected)
        flip = np.signbit(scale) != np.signbit(proposed)
        change = (
            (~fixed) & (scale != 0) & (proposed != 0) & (choices[replacement[r]] != 0)
        )
        direction[r] = np.where(change, flip.astype("u1"), signs[r])
    updates[:, 6::2] = replacement.reshape(len(block), -1)
    updates[:, 7::2] = _words(direction.reshape(len(block), 256), 1)
    return updates.tobytes()


def _discrete(kind, target, scale):
    ratio = np.divide(
        target, scale, out=np.zeros_like(target, dtype="f8"), where=scale != 0
    )
    if kind in ("S8_K", "Q8_ROW"):
        return np.clip(np.rint(ratio), -128, 127).astype("i1")
    if kind == "SF4":
        choice = np.searchsorted((MAG[1:] + MAG[:-1]) * 0.5, np.abs(ratio), side="left")
        return choice.astype("u1") | (np.signbit(ratio).astype("u1") << 3)
    top = (1 << BITS[kind]) - 1
    return np.clip(np.rint(ratio + 0.5 * top), 0, top).astype("u1")


@dataclass(frozen=True)
class StrataGrid(Slot):
    """Code bytes only for SF4 and Q8_ROW. Their auxiliary scales remain immutable."""

    source: Path | None = None
    columns: int = 0
    scale_at: int = 0
    outer_at: int = 0
    table: bytes = b""
    position: int = 0

    @property
    def editable(self):
        return (
            not self.locked
            and self.size > 0
            and (self.kind != "S2_E8P" or len(self.table) == 2048)
        )

    def layout(self):
        return super().layout() | dict(
            codec="Strata",
            fixed_scales=True,
            coordinates="stored",
            vector_width=8 if self.kind == "S2_E8P" else 1,
        )

    def granularity(self):
        if self.kind == "SF4":
            return 16, 8
        if self.kind == "Q8_ROW":
            return self.columns, self.columns
        return 256, SIZES[self.kind]

    def tile(self, shape, n, position):
        return replace(self, shape=shape, size=n, position=self.position + position)

    def _codes(self, raw):
        require(
            self.editable and len(raw) == self.size, "Mismatched Strata tensor storage"
        )
        if self.kind == "Q8_ROW":
            require(
                self.position % self.columns == 0 and len(raw) % self.columns == 0,
                "Incomplete Q8_ROW",
            )
            n = len(raw) // self.columns
            s = _read(
                self.source, self.scale_at + (self.position // self.columns) * 4, 4 * n
            )
            scale = np.frombuffer(s, "<f4")
            require(np.isfinite(scale).all(), "Nonfinite Q8_ROW scale")
            return np.frombuffer(raw, "i1").reshape(n, self.columns), scale[:, None]
        require(
            self.kind == "SF4" and self.position % 16 == 0 and len(raw) % 8 == 0,
            "Incomplete SF4 block",
        )
        a, b = struct.unpack("<ff", _read(self.source, self.outer_at, 8))
        require(
            math.isfinite(a) and math.isfinite(b) and b != 0, "Invalid SF4 outer ratio"
        )
        raw_scale = _read(
            self.source, self.scale_at + self.position // 16, len(raw) // 8
        )
        scale = _decode_float(np.frombuffer(raw_scale, "u1"), "F8_E4M3") * np.float32(
            a / b
        )
        require(np.isfinite(scale).all(), "Nonfinite SF4 scale")
        return _fields(np.frombuffer(raw, "u1").reshape(-1, 8), 4), scale[:, None]

    def decode(self, raw):
        require(
            self.editable and len(raw) == self.size, "Missing or locked Strata data"
        )
        if self.kind in BITS:
            return decode_blocks(raw, self.kind, self.table).reshape(self.shape)
        codes, scale = self._codes(raw)
        real = SF4_LEVELS[codes] if self.kind == "SF4" else codes.astype("f")
        values = real * scale
        require(np.isfinite(values).all(), "Invalid Strata value")
        return values.reshape(self.shape)

    def encode(self, values, previous, *, protect=False):
        require(
            self.editable
            and len(previous) == self.size
            and values.shape == self.shape
            and np.isfinite(values).all(),
            "Bad Strata update",
        )
        old = self.decode(previous)
        update = old != values
        if not np.any(update):
            return previous
        if self.kind in BITS:
            block, unit = _scale(previous, self.kind)
            if self.kind == "S2_E8P":
                return _vectors(block, unit, self.table, values, update)
            codes = _unpack(block, self.kind)
            scale = np.broadcast_to(unit[:, :, None], (len(unit), 4, 64)).reshape(
                codes.shape
            )
        else:
            codes, scale = self._codes(previous)
        mask = update.reshape(codes.shape) & (scale != 0)
        chosen = codes.copy()
        changed = values.reshape(codes.shape)[mask]
        chosen[mask] = _discrete(
            self.kind, changed.astype("f8"), np.broadcast_to(scale, codes.shape)[mask]
        )
        if self.kind == "SF4":
            return _words(chosen, 4).tobytes()
        if self.kind == "Q8_ROW":
            return chosen.tobytes()
        return _pack(block, self.kind, chosen)

    def round_point(self, index, proposals):
        """Screen scalar changes on frozen grids. Vector codes need a joint edit."""
        require(
            self.editable and self.kind != "S2_E8P",
            "Evaluate coupled vector codes with full staging",
        )
        point = int(np.ravel_multi_index(tuple(index), self.shape))
        unit, width = self.granularity()
        order, i = divmod(point, unit)
        local = self.tile((unit,), width, order * unit)
        source = _read(self.source, self.offset + order * width, width)
        if self.kind in BITS:
            scale = _scale(source, self.kind)[1][0, i // 64]
        else:
            scale = local._codes(source)[1][0, 0]
        target = np.asarray(proposals, dtype="f")
        require(np.isfinite(target).all(), "Invalid trial values")
        candidate = _discrete(self.kind, target.astype("f8"), scale)
        if self.kind == "SF4":
            levels = SF4_LEVELS[candidate]
        elif self.kind in ("S8_K", "Q8_ROW"):
            levels = candidate.astype("f")
        else:
            levels = candidate.astype("f") - np.float32(
                ((1 << BITS[self.kind]) - 1) * 0.5
            )
        return (levels * scale).astype("f8")
