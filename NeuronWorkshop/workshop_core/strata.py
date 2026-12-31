"""Strata v1.1 and v1.2 model files, declared tensors and expert directories.

Select a .strata file directly. Use pair_codebook for a drafter whose S2_E8P
table is in another checkpoint. A full snapshot checks the content hash of
each section. Baking refreshes only the checksums of touched sections.
"""

from __future__ import annotations

import hashlib
import io
import math
import struct
from collections import Counter

import numpy as np

from .common import (
    WorkshopError,
    as_int,
    json_new,
    keys,
    load,
    loads,
    name_ok,
    optional,
    publish_dir,
    relative,
    require,
    sha,
    shape_ok,
    sync_file,
)
from .model import KINDS, Model, Slot
from .strata_codes import BITS, CODES, SIZES, StrataGrid, decode_blocks

_SECTION = struct.Struct("<QQ32sIIQ")
_RECORD = struct.Struct("<HBBHHQIIII")
_CAP = 64 << 20


def _digest(f, start, length):
    h = hashlib.sha256()
    f.seek(start)
    while length:
        v = f.read(min(4 << 20, length))
        require(v, "Unexpected end of Strata section")
        h.update(v)
        length -= len(v)
    return h.digest()


def _take(f, start, length):
    f.seek(start)
    b = f.read(length)
    require(len(b) == length, "Truncated Strata data")
    return b


def _section(f, row, limit=_CAP):
    a, n, expected, *_ = row
    require(0 < n <= limit, "Missing or oversized Strata section")
    b = _take(f, a, n)
    require(hashlib.sha256(b).digest() == expected, "Strata section digest mismatch")
    return b


def _header(f):
    header = _take(f, 0, 4096)
    require(
        header.startswith(b"STRATA\0\1")
        and struct.unpack_from("<H", header, 14)[0] == 6,
        "Unsupported Strata header",
    )
    length = f.seek(0, 2)
    alternatives = []
    for origin in (16, 32):
        rows = list(_SECTION.iter_unpack(header[origin : origin + 6 * _SECTION.size]))
        if [r[3] for r in rows] == list(range(6)) and rows[0][1]:
            alternatives.append((origin, rows))
    require(len(alternatives) == 1, "Ambiguous or missing Strata section table")
    offset, rows = alternatives[0]
    require(
        not any(header[offset + 6 * _SECTION.size :]),
        "Unrecognized Strata header extension",
    )
    last = 4096
    for a, n, _, _, flags, reserved in sorted(rows):
        require(
            flags in (0, 1) and reserved == 0, "Unrecognized Strata section controls"
        )
        if n:
            require(last <= a <= length - n, "Overlapping or truncated Strata section")
            last = a + n
    zstd = optional("zstandard", "strata")
    raw = _section(f, rows[0])
    try:
        with zstd.ZstdDecompressor(max_window_size=1 << 26).stream_reader(
            io.BytesIO(raw), read_across_frames=False
        ) as reader:
            body = reader.read(_CAP + 1)
        require(0 < len(body) <= _CAP, "Invalid Strata manifest length")
        m = loads(body)
    except (zstd.ZstdError, ValueError) as ex:
        raise WorkshopError("Invalid Strata manifest") from ex
    require(
        type(m) is dict
        and m.get("format") in ("strata-v1.1", "strata-v1.1-vision", "strata_v1.2"),
        "Unknown Strata file version",
    )
    return m, offset, rows, length


def _geometry(m, trunk):
    mtp = m.get("shard_role") == "mtp_drafter_1L"
    if mtp:
        layout = {item["name"]: item["shape"] for item in trunk}
        down = [
            v for k, v in layout.items() if k.endswith("shared_expert.down_proj.weight")
        ]
        gate = [v for k, v in layout.items() if k.endswith("mlp.gate.weight")]
        count = as_int(m.get("num_experts"), "number of experts", 1)
        require(
            len(down) == 1 and len(down[0]) == 2 and gate == [[count, down[0][0]]],
            "Ambiguous MTP geometry",
        )
        layers = 1
        hidden, mid = down[0]
    else:
        cfg = m.get("config", {})
        require(
            type(cfg) is dict and type(cfg.get("text_config")) is dict,
            "Missing Strata text configuration",
        )
        cfg = cfg["text_config"]
        count = m.get("num_experts_per_layer", cfg.get("num_experts"))
        layers = m.get("num_physical_layers", cfg.get("num_hidden_layers"))
        hidden = cfg.get("hidden_size")
        mid = cfg.get("moe_intermediate_size", cfg.get("intermediate_size"))
    for n in (layers, count, hidden, mid):
        as_int(n, "expert dimension", 1, 1 << 24)
    require(
        count <= 65536 and layers * count <= 1_000_000 and hidden * mid % 256 == 0,
        "Invalid expert dimensions",
    )
    return mtp, layers, count, hidden, mid


class Strata(Model):
    """Keep offsets, metadata, smoothing, codebooks and padding fixed across a bake."""

    format = "strata"

    def __init__(self, path):
        super().__init__(path)
        self.blob = self.entry
        self.sections = {}
        self.table = b""
        self._layout = []
        attached = self.path.name.lower().endswith(".strata.json")
        if attached:
            spec = keys(
                load(self.path, limit=1 << 16),
                ["format", "file", "table_hex", "table_sha256", "from_sha256"],
            )
            self.blob = relative(spec["file"])
            require(
                spec["format"] == "workshop.strata.v1"
                and self.blob.lower().endswith(".strata")
                and type(spec["table_hex"]) is str
                and len(spec["table_hex"]) == 4096,
                "Invalid Strata codebook specification",
            )
            self.table = bytes.fromhex(spec["table_hex"])
            require(
                len(self.table) == 2048 and sha(self.table) == spec["table_sha256"],
                "Codebook digest mismatch",
            )
            from .common import check_digest

            check_digest(spec["from_sha256"])
            self.info["codebook_from"] = spec["from_sha256"]
        source = self.add_file(self.blob)
        with source.open("rb") as f:
            manifest, self.section_at, self.rows, self.length = _header(f)
            self.info.update(
                version=manifest["format"],
                section_bytes=[x[1] for x in self.rows],
                basis="Stored coordinates before runtime transformations",
                integrity="Full snapshots validate every stored section hash",
            )
            self._trunk(f, manifest)
            if self.rows[4][1]:
                self._experts(f, manifest)
            self._check_ranges()
            self._test_records(f)
        if attached:
            require(
                any(s.kind == "S2_E8P" for s in self.slots.values())
                and any(
                    x["code"] == "S2_E8P" and x.get("match")
                    for x in self.info["examples"]
                ),
                "The drafter must include a matching embedded S2_E8P reference",
            )
        if self.table:
            self.info["codebook_sha256"] = sha(self.table)
        self.info["storage_counts"] = dict(Counter(s.kind for s in self.slots.values()))
        del self._layout

    def _register(self, sid, key, k, shape, start, size, outer=None):
        a, n = self.rows[sid][:2]
        key = name_ok(key, "Strata tensor name")
        k = name_ok(k, "Strata storage type")
        shape = shape_ok(shape)
        count = math.prod(shape)
        require(
            0 < count and 0 < size <= n and a <= start <= a + n - size,
            "Strata tensor outside section",
        )
        self._layout.append((start, start + size))
        self.sections[key] = sid
        source = self.files[self.blob]
        if k == "Q8_ROW":
            require(
                len(shape) == 2 and size == count + shape[0] * 4,
                "Invalid Q8_ROW storage",
            )
            self.add(
                StrataGrid(
                    key,
                    shape,
                    k,
                    self.blob,
                    start + shape[0] * 4,
                    count,
                    source=source,
                    columns=shape[-1],
                    scale_at=start,
                )
            )
        elif k == "SF4":
            require(
                len(shape) == 2
                and outer is not None
                and shape[-1] % 16 == 0
                and size == count // 16 * 9,
                "Invalid SF4 storage",
            )
            self.add(
                StrataGrid(
                    key,
                    shape,
                    k,
                    self.blob,
                    start,
                    count // 2,
                    source=source,
                    scale_at=start + count // 2,
                    outer_at=outer,
                )
            )
        elif k in BITS:
            require(
                count % 256 == 0 and size == count // 256 * SIZES[k],
                "Invalid Strata superblock count",
            )
            locked = (
                "Use link-strata to provide the paired codebook"
                if k == "S2_E8P" and not self.table
                else ""
            )
            self.add(
                StrataGrid(
                    key,
                    shape,
                    k,
                    self.blob,
                    start,
                    size,
                    locked,
                    source=source,
                    table=self.table if k == "S2_E8P" else b"",
                )
            )
        else:
            if k in KINDS:
                require(
                    count * np.dtype(KINDS[k]).itemsize == size,
                    "Invalid Strata element width",
                )
            locked = (
                ""
                if k in ("F16", "F32", "F64", "BF16")
                else "Metadata, integer or unknown storage"
            )
            self.add(Slot(key, shape, k, self.blob, start, size, locked))

    def _trunk(self, f, m):
        parts = []
        for label in ("trunk_tensors", "dspark_tensors", "tensors"):
            items = m.get(label, [])
            require(type(items) is list, "Invalid Strata tensor list")
            sid = 3 if label == "tensors" and not self.rows[1][1] else 1
            require(
                not items or sid != 3 or not self.rows[4][1],
                "Expert directory cannot double as tensor storage",
            )
            for t in items:
                require(type(t) is dict, "Invalid Strata tensor")
                key = name_ok(t.get("name"))
                kind = name_ok(t.get("format", t.get("dtype")))
                kind = {
                    "bfloat16": "BF16",
                    "float16": "F16",
                    "float32": "F32",
                    "float64": "F64",
                }.get(kind, kind)
                offset = self.rows[sid][0] + as_int(t.get("offset"), "tensor offset")
                size = as_int(t.get("bytes", t.get("nbytes")), "tensor length", 1)
                shape = shape_ok(t.get("shape"))
                if key == "sq.e8p_tables":
                    require(
                        not self.table
                        and shape == (256, 8)
                        and kind == "U8"
                        and size == 2048,
                        "Invalid or duplicate vector codebook",
                    )
                    self.table = _take(f, offset, size)
                parts.append((sid, key, kind, shape, offset, size))
        require(parts, "No declared Strata tensors")
        for row in parts:
            self._register(*row)

    def _experts(self, f, m):
        mtp, layers, count, hidden, mid = _geometry(m, m.get("trunk_tensors", []))
        n = layers * count
        raw = _section(f, self.rows[3], limit=1 << 27)
        require(len(raw) >= n * _RECORD.size, "Missing Strata expert records")
        origin, extent = self.rows[4][:2]
        seen = set()
        reserved = []
        for i, row in enumerate(_RECORD.iter_unpack(raw[: n * _RECORD.size])):
            eid, gate, down, _, _, offset, total, cut, extra, trailer = row
            layer = i // count
            require(eid < count and (layer, eid) not in seen, "Ambiguous expert id")
            seen.add((layer, eid))
            require(
                0 < cut < total and offset + total <= extent and extra == trailer == 0,
                "Invalid expert allocation or additional controls",
            )
            reserved.append((offset, offset + total))
            require(
                gate in CODES and down in CODES and (gate == 15) == (down == 15),
                "Unsupported expert pair",
            )
            prefix = 16 if gate == 15 else (0 if mtp else 2 * mid)
            position = origin + offset
            for name, code, shape, start, stop, idx in (
                ("gate_up", gate, (2 * mid, hidden), prefix, cut, 0),
                ("down", down, (hidden, mid), cut, total, 1),
            ):
                elements = math.prod(shape)
                size = (
                    elements // 16 * 9
                    if code == 15
                    else elements // 256 * SIZES[CODES[code]]
                )
                require(
                    start + size <= stop and (idx or start + size == stop),
                    "Unexpected expert boundary",
                )
                key = f"layers.{layer}.experts.{eid}.{name}"
                self._register(
                    4,
                    key,
                    CODES[code],
                    shape,
                    position + start,
                    size,
                    position + 8 * idx if code == 15 else None,
                )
        last = 0
        for a, b in sorted(reserved):
            require(a >= last, "Expert allocations overlap")
            last = b
        self.info.update(
            experts=n,
            experts_per_layer=count,
            layers=layers,
            intermediate=mid,
            hidden=hidden,
            drafter=mtp,
        )

    def _check_ranges(self):
        last = 4096
        for start, end in sorted(self._layout):
            require(start >= last, "Overlapping Strata constants, scales or metadata")
            last = end

    def _test_records(self, f):
        results = self.info["examples"] = []
        if not self.rows[5][1] or self.info["version"] != "strata_v1.2":
            return
        raw = _section(f, self.rows[5])
        n = struct.unpack("<I", raw[:4])[0] if len(raw) >= 4 else 0
        require(0 < n <= len(raw) - 4, "Invalid Strata codec example header")
        descriptor = loads(raw[4 : 4 + n])
        require(
            type(descriptor) is dict
            and type(descriptor.get("records")) is list
            and len(descriptor["records"]) <= 128,
            "Missing Strata codec examples",
        )
        values = memoryview(raw)[4 + n :]
        for row in descriptor["records"]:
            require(
                type(row) is dict
                and row.get("code") in SIZES
                and row.get("code_id") == BITS[row["code"]],
                "Unknown Strata codec example",
            )
            kind = row["code"]
            n = as_int(row.get("n_elems"), "example size", 256, 1 << 20)
            length = as_int(row.get("enc_bytes"), "example bytes")
            start = as_int(row.get("enc_offset"), "encoded example offset")
            goal = as_int(row.get("dec_f16_offset"), "decoded example offset")
            require(
                n % 256 == 0
                and row.get("sb_bytes") == SIZES[kind]
                and length == n // 256 * SIZES[kind]
                and start + length <= len(values)
                and goal + 2 * n <= len(values),
                "Truncated Strata codec example",
            )
            if kind == "S2_E8P" and not self.table:
                results.append(dict(code=kind, skipped="Codebook required"))
                continue
            observed = decode_blocks(values[start : start + length], kind, self.table)
            target = np.frombuffer(values[goal : goal + 2 * n], "<f2")
            require(
                np.isfinite(target).all()
                and np.array_equal(observed.astype("<f2"), target),
                "Decoded values disagree with embedded reference for " + kind,
            )
            results.append(dict(code=kind, values=n, match=True))

    def file_hash(self, key):
        """Compute the file identity and all section hashes in one sequential pass."""
        if key != self.blob:
            return super().file_hash(key)
        from .progress import fingerprint

        path = self.files[key]
        regions = [
            (a, n, h, f"Strata section {i}")
            for a, n, h, i, *_ in sorted(self.rows)
            if n
        ]
        require(path.stat().st_size == self.length, "Strata length changed")
        return fingerprint(
            path, sections=regions, phase="Checking Strata model and sections"
        )

    def _hash_fields(self, edits):
        for index in sorted({self.sections[name] for name in edits}):
            a, n = self.rows[index][:2]
            yield self.section_at + index * _SECTION.size + 16, a, n

    def write(self, folder, edits):
        super().write(folder, edits)
        with (folder / self.blob).open("r+b") as f:
            for field, start, size in self._hash_fields(edits):
                digest = _digest(f, start, size)
                f.seek(field)
                require(f.write(digest) == 32, "Short Strata digest write")
            sync_file(f)

    def _verify_bytes(self, other, edits, skip=(), extra=()):
        require(
            not skip and not extra and self.blob == other.blob,
            "Cannot bypass Strata verification",
        )
        exemptions = []
        with other.files[other.blob].open("rb") as f:
            for field, start, size in self._hash_fields(edits):
                require(
                    _take(f, field, 32) == _digest(f, start, size),
                    "Changed Strata section has wrong digest",
                )
                exemptions.append((self.blob, field, 32))
        super()._verify_bytes(other, edits, extra=exemptions)


def pair_codebook(drafter, base, destination):
    """Copy a drafter and pin its validated vector table in a portable sidecar.

    Use a trusted matched base. Its entire file is verified once. An embedded
    drafter example covers only the vector indices it actually exercises.
    """
    draft = Strata(drafter).validate()
    host = Strata(base).validate()
    require(
        draft.entry == draft.blob
        and host.entry == host.blob
        and not draft.table
        and draft.info.get("drafter")
        and host.table
        and not host.info.get("drafter"),
        "Provide a bare drafter and a base with a vector table",
    )
    require(
        draft.info["hidden"] == host.info.get("hidden")
        and draft.info["experts_per_layer"] == host.info.get("experts_per_layer"),
        "Incompatible expert families",
    )
    original = draft.snapshot()
    base_hash = host.snapshot()["files"]["@"]["sha256"]
    with publish_dir(destination) as fresh:
        spec = dict(
            format="workshop.strata.v1",
            file=draft.blob,
            table_hex=host.table.hex(),
            table_sha256=sha(host.table),
            from_sha256=base_hash,
        )
        target = fresh / draft.blob
        from .progress import copy_file

        copy_file(draft.path, target)
        with target.open("r+b") as f:
            sync_file(f)
        entry = "model.strata.json"
        json_new(fresh / entry, spec)
        actual = Strata(fresh / entry).validate()
        require(
            actual.snapshot()["files"][draft.blob] == original["files"]["@"],
            "Drafter copy changed",
        )
        return dict(
            entry=entry,
            native_model=draft.blob,
            table_sha256=sha(host.table),
            base_sha256=base_hash,
            examples=actual.info["examples"],
            editable=actual.inspect()["editable"],
        )
