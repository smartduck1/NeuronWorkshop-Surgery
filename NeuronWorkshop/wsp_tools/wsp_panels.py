"""Immutable correctness panels for screening many model variants.

This module handles ALREADY GRADED outcomes. Use the full live observer for
prompt, decoder, token, test-input, rubric and repeat checks before promotion.
No model downloads. The bitset path uses only standard Python. from_array
uses NumPy for batch-aligned grades supplied as -1 (unknown), 0, or 1.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
from .wsp_chaintrace import need, digest


def _labels(seq):
    need(not isinstance(seq, (str, bytes)), "provide a sequence of labels")
    a = tuple(seq)
    need(
        bool(a) and all(type(k) is str and k.strip() for k in a) and len(set(a)) == len(a),
        "empty or duplicate label",
    )
    return a


def _union(masks):
    s = 0
    for v in masks:
        s |= v
    return s


def _bits(index):
    while index:
        b = index & -index
        yield b.bit_length() - 1
        index ^= b


def _mask(flags):
    # Build in bytes to avoid a growing big integer on every flag.
    a = bytearray((len(flags) + 7) // 8)
    for i, v in enumerate(flags):
        if v:
            a[i // 8] |= 1 << (i % 8)
    return int.from_bytes(a, "little")


@dataclass(frozen=True, slots=True)
class Panel:
    cases: tuple
    runs: tuple
    rubric: str
    signature: str = field(init=False, repr=False, compare=False)
    schedule: tuple = field(init=False, repr=False, compare=False)
    full: int = field(init=False, repr=False, compare=False)
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "cases", _labels(self.cases))
        object.__setattr__(self, "runs", _labels(self.runs))
        need(type(self.rubric) is str and self.rubric.strip(), "missing rubric identity")
        object.__setattr__(
            self, "signature", digest(["decisions-v1", self.cases, self.runs, self.rubric])
        )
        object.__setattr__(
            self, "schedule", tuple(sorted(range(len(self.runs)), key=self.runs.__getitem__))
        )
        object.__setattr__(self, "full", (1 << len(self.cases)) - 1)
        object.__setattr__(self, "size", (len(self.cases) + 7) // 8)

    @classmethod
    def from_mapping(cls, grid, *, rubric):
        need(isinstance(grid, dict) and grid, "need named runs")
        keys = _labels(grid)
        first = grid[keys[0]]
        need(isinstance(first, dict), "need cases")
        p = cls(tuple(sorted(_labels(first))), tuple(sorted(keys)), rubric)
        return p, p.pack(grid)

    def pack(self, values):
        need(isinstance(values, dict) and values.keys() == set(self.runs), "unmatched runs")
        hits = []
        unknown = []
        for k in self.runs:
            row = values[k]
            need(
                isinstance(row, dict)
                and len(row) == len(self.cases)
                and all(i in row for i in self.cases),
                "unmatched cases",
            )
            a = [row[i] for i in self.cases]
            need(all(type(t) is bool or t is None for t in a), "invalid grades")
            hits.append(_mask(a))
            unknown.append(_mask([t is None for t in a]))
        return Frame(self, tuple(hits), tuple(unknown))

    def from_array(self, grades, *, cases, runs):
        """Pack a dense [runs,cases] boolean or signed integer array. Verify both axes."""
        import numpy as np

        need(tuple(cases) == self.cases and tuple(runs) == self.runs, "reordered axes")
        need(
            type(grades) is np.ndarray
            and grades.dtype.kind in "bi"
            and grades.shape == (len(self.runs), len(self.cases))
            and (grades.dtype.kind == "b" or grades.min() >= -1 and grades.max() <= 1),
            "expected -1,0,1 or boolean grades",
        )

        def collect(a):
            return tuple(
                int.from_bytes(row.tobytes(), "little")
                for row in np.packbits(a, axis=1, bitorder="little")
            )

        if grades.dtype.kind == "b":
            return Frame(self, collect(grades), (0,) * len(self.runs))
        return Frame(self, collect(grades == 1), collect(grades < 0))

    def unpack(self, data):
        need(
            type(data) is bytes and len(data) == 68 + len(self.runs) * 2 * self.size,
            "unexpected byte count",
        )
        need(data[:4] == b"GR01" and data[4:36] == bytes.fromhex(self.signature), "different panel")
        need(data[-32:] == hashlib.sha256(data[:-32]).digest(), "damaged frame")
        codes = tuple(
            int.from_bytes(data[i : i + self.size], "little")
            for i in range(36, len(data) - 32, self.size)
        )
        return Frame(self, codes[::2], codes[1::2])

    def names(self, mask):
        need(type(mask) is int and 0 <= mask <= self.full, "invalid bitset")
        if not mask:
            return []
        if mask.bit_count() * 16 > len(self.cases):
            a = mask.to_bytes(self.size, "little")
            return sorted(n for i, n in enumerate(self.cases) if a[i // 8] & (1 << (i % 8)))
        return sorted(self.cases[i] for i in _bits(mask))


@dataclass(frozen=True, slots=True)
class Frame:
    panel: Panel
    hits: tuple
    unknown: tuple

    def __post_init__(self):
        p = self.panel
        need(
            isinstance(p, Panel)
            and type(self.hits) is tuple
            and type(self.unknown) is tuple
            and len(p.runs) == len(self.hits) == len(self.unknown)
            and all(
                type(a) is int
                and type(b) is int
                and 0 <= a <= p.full
                and 0 <= b <= p.full
                and not (a & b)
                for a, b in zip(self.hits, self.unknown)
            ),
            "invalid, overlapping or missing bits",
        )

    def encode(self):
        p = self.panel
        blob = (
            b"GR01"
            + bytes.fromhex(p.signature)
            + b"".join(
                t.to_bytes(p.size, "little") for row in zip(self.hits, self.unknown) for t in row
            )
        )
        return blob + hashlib.sha256(blob).digest()

    def mapping(self):
        p = self.panel

        def row(h, u):
            a, b = (v.to_bytes(p.size, "little") for v in (h, u))
            return {
                name: None if b[i // 8] & (1 << (i % 8)) else bool(a[i // 8] & (1 << (i % 8)))
                for i, name in enumerate(p.cases)
            }

        return {k: row(h, u) for k, h, u in zip(p.runs, self.hits, self.unknown)}

    def common(self):
        a = self.hits[0]
        for mask in self.hits[1:]:
            a &= mask
        return a


@dataclass(frozen=True, slots=True)
class Screen:
    after_all: int
    missing: int
    pending: int
    gains: int
    stabilized: int
    consistent_losses: int
    intermittent: int

    @property
    def clear(self):
        return not (self.pending or self.missing)

    def counts(self):
        return {k: getattr(self, k).bit_count() for k in self.__slots__} | dict(clear=self.clear)


@dataclass(frozen=True, slots=True, init=False)
class Guard:
    """Protect every previous success. Never use counts alone to release weights."""

    baseline: Frame
    required: int
    pending: int
    stable: int

    def __init__(self, baseline, *references):
        need(
            isinstance(baseline, Frame)
            and all(isinstance(r, Frame) and r.panel == baseline.panel for r in references),
            "incompatible references",
        )
        all_frames = (baseline,) + references
        object.__setattr__(self, "baseline", baseline)
        object.__setattr__(self, "required", _union(t for r in all_frames for t in r.hits))
        object.__setattr__(self, "pending", _union(t for r in all_frames for t in r.unknown))
        object.__setattr__(self, "stable", baseline.common())

    def screen(self, candidate):
        need(
            isinstance(candidate, Frame)
            and (candidate.panel is self.baseline.panel or candidate.panel == self.baseline.panel),
            "mismatched panel",
        )
        now = candidate.common()
        before = self.required
        pending = self.pending | _union(candidate.unknown)
        incorrect = _union(~(a | b) for a, b in zip(candidate.hits, candidate.unknown))
        return Screen(
            now,
            before & ~now,
            pending,
            now & ~(before | self.pending),
            now & before & ~self.stable,
            self.stable & ~now,
            incorrect & _union(candidate.hits),
        )

    def explain(self, candidate):
        v = self.screen(candidate)
        p = self.baseline.panel
        first = {}
        remain = v.missing
        by_run = {}
        for i in p.schedule:
            key = p.runs[i]
            old, new = self.baseline.hits[i], candidate.hits[i]
            by_run[key] = dict(
                before=old.bit_count(),
                after=new.bit_count(),
                gained=(new & ~old).bit_count(),
                lost=(old & ~new).bit_count(),
            )
            if remain:
                for name in p.names(remain & ~new):
                    first[name] = key
                remain &= new
        return dict(
            cases=len(p.cases),
            runs=len(p.runs),
            before_all=self.stable.bit_count(),
            after_all=v.after_all.bit_count(),
            required=self.required.bit_count(),
            retained=(self.required & v.after_all).bit_count(),
            gains=p.names(v.gains),
            stabilized=p.names(v.stabilized),
            missing=p.names(v.missing),
            consistent_losses=p.names(v.consistent_losses),
            intermittent=p.names(v.intermittent),
            pending=p.names(v.pending),
            first_missing_schedule=first,
            by_run=by_run,
            clear=v.clear,
        )
