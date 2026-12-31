"""Bounded GGUF v2/v3 inspection and split-file validation, without mapping whole shards.

Use the first filename in a split. Tensor offsets are relative to each shard's
aligned data start. This parser reads the few metadata values required for
layout and skips long tokenizer tables.
"""

from __future__ import annotations

import math
import re
import struct

from .common import name_ok, require, shape_ok
from .model import Slot

# ID, block width and encoded bytes, including auxiliary values.
TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}
DIMS = {k: (n, b) for k, n, b in TYPES.values()}
_PART = re.compile(r"^(.+)-(\d{5})-of-(\d{5})(\.gguf)$", re.I | re.ASCII)
_SCALAR = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_SPLIT = {"split.count", "split.no", "split.tensors.count"}


class _Header:
    def __init__(self, f, length):
        self.f = f
        self.end = length
        self.pos = f.tell()

    def take(self, n):
        require(0 <= n <= self.end - self.pos, "Truncated GGUF metadata")
        raw = self.f.read(n)
        self.pos += len(raw)
        require(len(raw) == n, "Unexpected EOF in GGUF")
        return raw

    def skip(self, n):
        if n <= 4096:
            self.take(n)
        else:
            require(n <= self.end - self.pos, "Invalid GGUF data extent")
            self.f.seek(n, 1)
            self.pos += n

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def text(self):
        n = self.number("Q")
        require(0 < n <= 4096, "Oversized or empty GGUF name")
        return name_ok(self.take(n).decode("utf8"))

    def discard(self, kind, count=1, depth=0):
        require(depth <= 6, "Too many nested metadata arrays")
        if kind in _SCALAR:
            self.skip(count * struct.calcsize("<" + _SCALAR[kind]))
        elif kind == 8:
            require(
                count <= min(16_777_216, (self.end - self.pos) // 8),
                "Invalid GGUF string list",
            )
            for _ in range(count):
                self.skip(self.number("Q"))
        elif kind == 9:
            require(
                count <= min(1_000_000, (self.end - self.pos) // 12),
                "Invalid GGUF array count",
            )
            for _ in range(count):
                subtype = self.number("I")
                n = self.number("Q")
                self.discard(subtype, n, depth + 1)
        else:
            raise ValueError("Unknown GGUF field type")

    def read(self):
        require(self.take(4) == b"GGUF", "Expected GGUF little-endian magic")
        version = self.number("I")
        require(version in (2, 3), "Use a little-endian GGUF version 2 or 3 file")
        entries, names = self.number("Q"), self.number("Q")
        require(
            entries <= min(1_000_000, self.end // 32)
            and names <= min(1_000_000, self.end // 12),
            "Invalid GGUF directory counts",
        )
        seen = set()
        meta = {}
        for _ in range(names):
            tag = self.text()
            require(tag not in seen, "Repeated GGUF field " + tag)
            seen.add(tag)
            typ = self.number("I")
            if tag in _SPLIT or tag == "general.alignment":
                require(typ in (2, 4, 5, 10), "Wrong integer type for " + tag)
                meta[tag] = self.number(_SCALAR[typ])
            elif tag == "general.architecture":
                require(typ == 8, "Invalid GGUF architecture")
                meta[tag] = self.text()
            else:
                self.discard(typ)
        require(
            not _SPLIT.intersection(meta) or _SPLIT <= meta.keys(),
            "Partial GGUF split metadata",
        )
        alignment = meta.get("general.alignment", 32)
        require(
            8 <= alignment <= 1 << 20 and (alignment & (alignment - 1)) == 0,
            "Invalid GGUF alignment",
        )
        tensors = []
        for _ in range(entries):
            tag = self.text()
            ndim = self.number("I")
            require(1 <= ndim <= 4, "Invalid GGUF tensor rank")
            shape = shape_ok(list(reversed([self.number("Q") for _ in range(ndim)])))
            dtype = self.number("I")
            offset = self.number("Q")
            require(dtype in TYPES, f"Unrecognized GGUF type {dtype} for {tag}")
            name, width, storage = TYPES[dtype]
            require(
                math.prod(shape) > 0
                and shape[-1] % width == 0
                and offset % alignment == 0,
                "Invalid layout for " + tag,
            )
            tensors.append(
                (tag, shape, name, offset, math.prod(shape) // width * storage)
            )
        begin = (self.pos + alignment - 1) // alignment * alignment
        require(not entries or begin <= self.end, "Truncated GGUF header padding")
        return dict(
            alignment=alignment,
            fields=names,
            version=version,
            start=begin,
            split=meta.get("split.count", 1),
            index=meta.get("split.no", 0),
            total=meta.get("split.tensors.count", entries),
            architecture=meta.get("general.architecture"),
        ), tensors


def read_directory(path):
    """Return layout fields and (name, shape, storage, relative offset, bytes) rows."""
    with path.open("rb", buffering=1 << 20) as f:
        return _Header(f, path.stat().st_size).read()


def populate(model):
    """Attach all shards to a single model identity, refusing mixed or missing parts."""
    from .gguf_grids import FROZEN, Grid

    first, rows = read_directory(model.path)
    count = first["split"]
    require(
        1 <= count <= 65535 and 0 < first["total"] <= 1_000_000,
        "Invalid GGUF split count",
    )
    match = _PART.fullmatch(model.entry)
    require(first["index"] == 0, "Open the first GGUF shard (-00001-of-.....gguf)")
    if count > 1 or match:
        require(
            match and int(match[2]) == 1 and int(match[3]) == count,
            "GGUF filename and declared split count do not match",
        )
    inventory = []
    for i in range(count):
        if i == 0:
            key = model.entry
            header = first
        else:
            key = f"{match[1]}-{i + 1:05d}-of-{count:05d}{match[4]}"
            path = model.add_file(key)
            header, rows = read_directory(path)
            require(
                header["index"] == i
                and all(
                    header[name] == first[name]
                    for name in ("split", "total", "version")
                )
                and header["architecture"] in (None, first["architecture"]),
                "Incompatible GGUF shard " + key,
            )
        require(rows or (not i and count > 1), "Empty GGUF shard")
        inventory.append(
            dict(file=key, tensors=len(rows), alignment=header["alignment"])
        )
        for name, shape, kind, offset, size in rows:
            cls = Grid if kind in FROZEN else Slot
            model.add(
                cls(
                    name,
                    shape,
                    kind,
                    key,
                    header["start"] + offset,
                    size,
                    **({"source": model.files[key]} if cls is Grid else {}),
                )
            )
    require(
        len(model.slots) == first["total"],
        "GGUF total tensor count disagrees with shards",
    )
    model.info.update(
        metadata_fields=first["fields"],
        version=first["version"],
        alignment=first["alignment"],
        architecture=first["architecture"],
        shards=count,
        parts=inventory,
    )
    if count > 1:
        model.format = "gguf-split"
