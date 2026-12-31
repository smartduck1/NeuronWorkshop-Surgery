"""Direct, aligned PyTorch ZIP storage edits and CRC repair.

A data-only reader handles common little-endian state dictionaries, without a
torch installation. Preserve archive offsets and object metadata and update
the ZIP checksums, including the optional PyTorch serialization identifier.
Keep legacy non-ZIP state dictionaries on the explicitly trusted native path.
"""

from __future__ import annotations

import struct
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .common import WorkshopError, relative, require, sync_file
from .model import KINDS, Model, Slot
from .state_index import state_index


@dataclass(frozen=True)
class _Record:
    key: str
    size: int
    start: int
    crc: int
    fields: tuple
    descriptor: bool


def _at(f, start, n):
    f.seek(start)
    data = f.read(n)
    require(len(data) == n, "Truncated PyTorch record")
    return data


def _directory(f, z, *, arrays=False):
    entries = z.infolist()
    require(1 <= len(entries) <= 1_000_000, "Invalid state archive size")
    prefix = "" if arrays else entries[0].filename.split("/")[0] + "/"
    central = z.start_dir
    previous = 0
    records = {}
    for t in entries:
        require(
            t.filename.startswith(prefix)
            and t.orig_filename == t.filename
            and not t.is_dir(),
            "Unexpected tensor archive member name",
        )
        key = t.filename if arrays else relative(t.filename[len(prefix) :])
        require(key not in records, "Repeated storage file")
        require(
            t.compress_type == zipfile.ZIP_STORED
            and t.flag_bits & ~0x808 == 0
            and t.file_size == t.compress_size,
            "Expected uncompressed tensor records without encryption",
        )
        header = _at(f, central, 46)
        require(header[:4] == b"PK\x01\x02", "Bad ZIP directory")
        names, extra, comment = struct.unpack_from("<HHH", header, 28)
        filename = t.filename.encode("utf8" if t.flag_bits & 0x800 else "cp437")
        require(
            _at(f, central + 46, names) == filename
            and struct.unpack_from("<I", header, 16)[0] == t.CRC,
            "Directory entry changed",
        )
        local = t.header_offset
        require(
            previous <= local < z.start_dir, "Overlapping or unordered storage records"
        )
        h = _at(f, local, 30)
        flags, compression = struct.unpack_from("<HH", h, 6)
        n, k = struct.unpack_from("<HH", h, 26)
        require(
            h[:4] == b"PK\x03\x04"
            and flags == t.flag_bits
            and compression == 0
            and _at(f, local + 30, n) == filename,
            "Invalid local ZIP entry",
        )
        offset = local + 30 + n + k
        end = offset + t.file_size
        descriptor = bool(flags & 8)
        stored = struct.unpack_from("<I", h, 14)[0]
        fields = [central + 16]
        if descriptor:
            require(stored == 0, "Unexpected local checksum with data descriptor")
            require(_at(f, end, 4) == b"PK\x07\x08", "Missing ZIP descriptor")
            expected = struct.unpack("<I", _at(f, end + 4, 4))[0]
            require(expected == t.CRC, "CRC fields disagree")
            sizes = _at(f, end + 8, 16)
            if struct.unpack_from("<II", sizes) == (t.file_size, t.file_size):
                previous = end + 16
            else:
                require(
                    struct.unpack("<QQ", sizes) == (t.file_size, t.file_size),
                    "Bad ZIP64 descriptor",
                )
                previous = end + 24
            fields.append(end + 4)
        else:
            require(stored == t.CRC, "Invalid local checksum")
            fields.append(local + 14)
            previous = end
        require(previous <= z.start_dir, "Overlapping ZIP payload and directory")
        records[key] = _Record(
            key, t.file_size, offset, t.CRC, tuple(fields), descriptor
        )
        central += 46 + names + extra + comment
    return records


def _identity(records, changes):
    # Align with c10::hash_combine used by PyTorchStreamWriter on 64-bit hosts.
    state = 0
    for key, r in records.items():
        if key == ".data/serialization_id":
            break
        if r.descriptor:
            value = changes.get(key, r.crc)
            state = (state ^ (value + 0x9E3779B9 + (state << 6) + (state >> 2))) & (
                (1 << 64) - 1
            )
    return f"{state:020d}".encode("ascii")


def _metadata(f, entry, max_len):
    require(0 < entry.size <= max_len, "Unexpected PyTorch archive metadata size")
    raw = _at(f, entry.start, entry.size)
    require(
        zlib.crc32(raw) == entry.crc,
        "Bad state metadata checksum or CRC recording disabled",
    )
    return raw


def _crc(f, r):
    from .progress import measure

    f.seek(r.start)
    crc = 0
    n = r.size
    with measure("Checking tensor CRC", n) as done:
        while n:
            b = f.read(min(n, 4 << 20))
            require(b, "Truncated ZIP data record")
            crc = zlib.crc32(b, crc)
            n -= len(b)
            done(len(b))
    return crc


def _field(f, position, data):
    f.seek(position)
    require(f.write(data) == len(data), "Short ZIP header update")


class TorchZip(Model):
    """A plain tensor dictionary with unchanged record lengths and validated CRC words."""

    format = "torch-state"

    def __init__(self, path):
        super().__init__(path)
        with self.path.open("rb") as f, zipfile.ZipFile(f) as archive:
            self.records = rec = _directory(f, archive)
            require(
                "data.pkl" in rec and "version" in rec,
                "Expected PyTorch tensor archive",
            )
            if "byteorder" in rec:
                require(
                    _metadata(f, rec["byteorder"], 64) == b"little",
                    "Expected little-endian PyTorch data",
                )
            self.state = state_index(_metadata(f, rec["data.pkl"], 64 << 20))
            self.identity = rec.get(".data/serialization_id")
            if self.identity:
                value = _metadata(f, self.identity, 40)
                require(
                    len(value) == 40
                    and value.isdigit()
                    and value[-20:] == _identity(rec, {}),
                    "Unsupported or inconsistent PyTorch serialization ID",
                )
                self.id_prefix = value[:20]
        refs = defaultdict(list)
        by_key = {}
        for name, x in self.state.items():
            key = "data/" + x.storage.key
            require(
                key in rec
                and rec[key].size == x.storage.size
                and x.storage == by_key.setdefault(key, x.storage),
                "Missing or conflicting PyTorch tensor record",
            )
            if x.size:
                refs[key].append(name)
        aliases = sorted(sorted(group) for group in refs.values() if len(group) > 1)
        self.info.update(aliases=aliases, storage="direct ZIP", records=len(rec))
        for name, x in self.state.items():
            key = "data/" + x.storage.key
            lock = (
                "Aliased storage"
                if len(refs[key]) > 1
                else "Non-contiguous storage"
                if not x.contiguous
                else ""
            )
            pos = None if lock else rec[key].start + x.offset
            self.add(Slot(name, x.shape, x.kind, self.entry, pos, x.size, lock))

    def file_hash(self, key):
        """Check every ZIP member while computing the source identity."""
        from .progress import fingerprint

        require(key == self.entry, "Unexpected PyTorch file")
        sections = []
        for r in self.records.values():
            if r.size:
                sections.append(
                    (r.start, r.size, struct.pack("<I", r.crc), "PyTorch " + r.key)
                )
            else:
                require(r.crc == 0, "Invalid CRC for empty PyTorch storage")
        return fingerprint(
            self.path,
            sections=sections,
            section_hash="crc32",
            phase="Checking PyTorch model and records",
        )

    def raw(self, name):
        slot = self.slot(name, edit=False)
        if slot.offset is not None:
            return super().raw(name)
        x = self.state[name]
        r = self.records["data/" + x.storage.key]
        # Non-contiguous views are read-only, and never overlap an editable record.
        if not x.size:
            return b""
        require(
            x.size <= max(r.size, 64 << 20),
            "Refusing to expand an oversized broadcast view",
        )
        with self.path.open("rb") as f:
            raw = _at(f, r.start, r.size)
        return np.ndarray(
            x.shape, dtype=KINDS[x.kind], buffer=raw, offset=x.offset, strides=x.strides
        ).tobytes()

    def _changed(self, edits):
        return {"data/" + self.state[k].storage.key for k in edits}

    def write(self, folder, edits):
        super().write(folder, edits)
        changes = {}
        with self.path.open("rb") as original, (folder / self.entry).open("r+b") as f:
            for key in self._changed(edits):
                r = self.records[key]
                require(_crc(original, r) == r.crc, "Damaged original PyTorch tensor")
                changes[key] = _crc(f, r)
            if self.identity and changes:
                value = self.id_prefix + _identity(self.records, changes)
                _field(f, self.identity.start, value)
                changes[self.identity.key] = zlib.crc32(value)
            for key, value in changes.items():
                for position in self.records[key].fields:
                    _field(f, position, struct.pack("<I", value))
            sync_file(f)

    def _verify_bytes(self, other, edits, skip=(), extra=()):
        require(
            not skip and not extra and isinstance(other, TorchZip),
            "Cannot suppress PyTorch byte checks",
        )
        changed = self._changed(edits)
        allowed = []
        if self.identity and changed:
            require(
                other.identity is not None and self.id_prefix == other.id_prefix,
                "Serialization id prefix changed",
            )
            changed.add(self.identity.key)
            allowed.append((self.entry, self.identity.start + 20, 20))
        with other.path.open("rb") as f:
            for key in changed:
                r = self.records[key]
                z = other.records[key]
                require(
                    (r.start, r.size, r.fields) == (z.start, z.size, z.fields)
                    and _crc(f, z) == z.crc,
                    "Bad checksum after PyTorch edit",
                )
                allowed.extend((self.entry, i, 4) for i in r.fields)
        super()._verify_bytes(other, edits, extra=allowed)


def open_torch(path):
    """Open an explicitly trusted tensor file. Legacy non-ZIP files need PyTorch."""
    if zipfile.is_zipfile(path):
        try:
            return TorchZip(path)
        except zipfile.BadZipFile as e:
            raise WorkshopError("Malformed PyTorch ZIP file") from e
    from .extra import Torch

    return Torch(path)
