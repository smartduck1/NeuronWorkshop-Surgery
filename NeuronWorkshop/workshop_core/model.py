"""Logical tensors, physical byte ranges and verified fresh copies.

A codec edits physical storage. A proposed update is rounded exactly once for an
edited tensor per revision. Unedited ranges never pass through a numerical cast.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .kquant import KQUANTS
from .common import (WorkshopError, as_int, digest, hashfile, inside, is_link, name_ok,
                     relative, require, sha, shape_ok, sync_file)

KINDS = {
    "F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1",
    "BOOL": "?", "F8_E4M3": "u1", "F8_E5M2": "u1", "F8_E8M0": "u1",
    "C64": "<c8", "C128": "<c16",
}
FLOATS = ("F16", "F32", "F64", "BF16")
QUANT = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0") + KQUANTS


def numpy_kind(dtype):
    dtype = np.dtype(dtype)
    require(not dtype.hasobject and not dtype.fields and dtype.subdtype is None,
            "Object, structured and nested dtypes are unsupported")
    if dtype.name == "bfloat16":
        return "BF16"
    for key, code in KINDS.items():
        if key != "BF16" and dtype == np.dtype(code):
            return key
    raise WorkshopError(f"Unsupported or big-endian storage {dtype}")


@dataclass(frozen=True)
class Slot:
    name: str
    shape: tuple[int, ...]
    kind: str
    file: str
    offset: int | None
    size: int
    locked: str = ""

    def __post_init__(self):
        name_ok(self.name, "tensor name")
        shape_ok(self.shape)
        as_int(self.size, "storage size")
        if self.offset is not None:
            as_int(self.offset, "tensor offset")
        if self.kind in KINDS:
            require(math.prod(self.shape) * np.dtype(KINDS[self.kind]).itemsize == self.size,
                    f"Incorrect length for {self.name}")

    @property
    def editable(self):
        return self.kind in FLOATS + QUANT and self.size > 0 and not self.locked

    def layout(self):
        return dict(name=self.name, shape=list(self.shape), storage=self.kind,
                    bytes=self.size, editable=self.editable, locked=self.locked)

    def decode(self, raw):
        require(len(raw) == self.size and self.editable, f"Not editable: {self.name} {self.locked}")
        if self.kind == "BF16":
            values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        elif self.kind in FLOATS:
            values = np.frombuffer(raw, KINDS[self.kind])
        else:
            from .kquant import decode
            values = decode(self.kind,np.frombuffer(raw,"u1"))
        result = values.reshape(self.shape)
        require(np.isfinite(result).all(), f"Nonfinite data in {self.name}")
        return result

    def encode(self, values, previous, *, protect=False):
        require(values.shape == self.shape and self.editable and np.isfinite(values).all(),
                f"Invalid result for {self.name}")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if self.kind == "BF16":
                bits = values.astype("<f4").view("<u4")
                bits = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
                raw = (bits >> 16).astype("<u2").tobytes()
            elif self.kind in FLOATS:
                raw = values.astype(KINDS[self.kind], copy=False).tobytes(order="C")
            else:
                from .gguf_io import DIMS
                block, width = DIMS[self.kind]
                source = self.decode(previous).reshape(-1, block)
                request = values.astype("f4").reshape(-1, block)
                mask = np.any(source != request, axis=1)
                packed = np.frombuffer(previous, "u1").reshape(-1, width).copy()
                if mask.any():
                    if self.kind in KQUANTS:
                        from .kquant import fit
                        packed[mask] = fit(self.kind, request[mask], packed[mask], protect=protect)
                    else:
                        from .kquant import fit_small
                        packed[mask] = fit_small(self.kind, request[mask], packed[mask], protect=protect)
                raw = packed.tobytes()
        self.decode(raw)  # catches overflow after the actual storage conversion
        return raw


class Model:
    """Read-only source with a default writer for byte-addressable, fixed-size formats."""
    format = ""
    direct = True

    def __init__(self, path):
        path = Path(path).absolute()
        require(path.exists() and not is_link(path), "Select an existing, unlinked model path")
        self.path = path.resolve(strict=True)
        self.root = self.path if self.path.is_dir() else self.path.parent
        self.entry = "" if self.path.is_dir() else relative(self.path.name)
        self.files = {}
        self.slots = {}
        self.info = {}
        self._seen = {}
        self._parts = {}
        if self.entry:
            self.add_file(self.entry)

    def add_file(self, filename):
        if filename not in self.files:
            key = filename.casefold()
            require(key not in self._seen, "Ambiguous case-insensitive file name")
            path = inside(self.root, filename)
            self._seen[key] = filename
            self.files[filename] = path
        return self.files[filename]

    def add(self, slot: Slot):
        require(slot.name not in self.slots, f"Duplicate tensor name {slot.name!r}")
        self.add_file(slot.file)
        self.slots[slot.name] = slot

    def add_parts(self, slot, parts):
        """Register consecutive pieces of one tensor, even if a cut splits a scalar."""
        parts=tuple(parts)
        require(parts and parts[0][:2]==(slot.file,slot.offset),
                "First piece must begin at the declared position")
        for file,offset,size in parts:
            self.add_file(relative(file))
            as_int(offset,"byte offset")
            as_int(size,"number of bytes")
            require(size or (slot.size==0 and len(parts)==1),"Empty storage fragment")
        require(sum(n for _,_,n in parts)==slot.size,"Storage pieces do not cover the tensor")
        self.add(slot)
        if len(parts)>1:self._parts[slot.name]=parts

    def segments(self,slot):
        """List physical ranges in logical order. Empty for container-managed data."""
        if slot.offset is None:return ()
        return self._parts.get(slot.name,((slot.file,slot.offset,slot.size),))

    def validate(self):
        require(self.slots, "This file has no readable tensors")
        bounds = {name: path.stat().st_size for name, path in self.files.items()}
        end = {}
        pieces=sorted((file,offset,size,s.name)for s in self.slots.values()
                      for file,offset,size in self.segments(s))
        for file,offset,size,name in pieces:
            require(offset+size<=bounds[file] and (size==0 or end.get(file,0)<=offset),
                    f"Overlapping or truncated storage for {name!r}")
            if size:end[file]=offset+size
        return self

    def file_hash(self,key):
        """Verify any embedded checksums and compute this whole file's SHA-256."""
        return hashfile(self.files[key])

    def snapshot(self):
        """Content, schema and sidecars bind every patch to the original model."""
        files = {}
        for key, f in sorted(self.files.items()):
            require(inside(self.root, key) == f, "Input path changed")
            k = "@" if self.entry and key == self.entry else key
            require(k not in files, "Reserved model filename")
            files[k] = dict(size=f.stat().st_size, sha256=self.file_hash(key))
        return dict(format=self.format, files=files, schema=self.schema())

    def schema(self):
        return digest([self.slots[k].layout() for k in sorted(self.slots)])

    def inspect(self):
        return dict(format=self.format, entry=self.entry, tensors=len(self.slots),
                    editable=sum(s.editable for s in self.slots.values()),
                    bytes=sum(f.stat().st_size for f in self.files.values()),
                    metadata=self.info,
                    items=[s.layout() | dict(file=s.file) for s in self.slots.values()])

    def slot(self, name, *, edit=True):
        require(name in self.slots, f"No tensor named {name!r}")
        s = self.slots[name]
        require(not edit or s.editable, f"Cannot edit {name} ({s.kind}) {s.locked}")
        return s

    def raw(self, name):
        s = self.slot(name, edit=False)
        if name in self._parts:return b"".join(self.blocks(name))
        require(s.offset is not None, "Missing file offset")
        with self.files[s.file].open("rb") as f:
            f.seek(s.offset)
            raw = f.read(s.size)
        require(len(raw) == s.size, f"Short read for {name}")
        return raw

    def blocks(self,name,length=1<<20):
        """Read an entire slot in contiguous pieces, without decoding direct storage."""
        s=self.slot(name,edit=False)
        as_int(length,"block length",1)
        if name in self._parts:
            carry=bytearray()
            for filename,offset,length0 in self._parts[name]:
                with self.files[filename].open("rb")as f:
                    f.seek(offset)
                    while length0:
                        size=min(length-len(carry),length0)
                        part=f.read(size)
                        require(len(part)==size,f"Short read for {name}")
                        length0-=size
                        if size==length:
                            yield part
                        else:
                            carry.extend(part)
                            if len(carry)==length:
                                yield bytes(carry)
                                carry.clear()
            if carry:yield bytes(carry)
        elif s.offset is None:
            data=self.raw(name)
            for i in range(0,s.size,length):
                yield data[i:i+length]
        else:
            with self.files[s.file].open("rb")as f:
                f.seek(s.offset)
                for i in range(0,s.size,length):
                    n=min(length,s.size-i)
                    data=f.read(n)
                    require(len(data)==n,f"Short read for {name}")
                    yield data

    def read(self, name):
        return self.slot(name).decode(self.raw(name))

    def _copy(self, folder, skip=()):
        for key, path in self.files.items():
            if key not in skip:
                target = folder / key
                target.parent.mkdir(exist_ok=True, parents=True)
                require(not target.exists() and not is_link(target), "Model destination occupied")
                from .progress import copy_file
                copy_file(path, target)
                with target.open("r+b") as f:
                    sync_file(f)

    def _direct_write(self,folder,edits,names=None):
        for key in edits if names is None else names:
            s=self.slot(key)
            require(s.offset is not None, "Cannot patch virtual storage directly")
            content=edits.blocks(key)if hasattr(edits,"blocks")else [edits[key]]
            if key in self._parts:
                chunks=iter(content)
                view=memoryview(b"")
                for filename,offset,remaining in self._parts[key]:
                    with (folder/filename).open("r+b")as f:
                        f.seek(offset)
                        while remaining:
                            if not view:
                                chunk=next(chunks,None)
                                require(chunk,"Short fragment payload")
                                view=memoryview(chunk)
                            n=min(len(view),remaining)
                            require(f.write(view[:n])==n,"Short fragment write")
                            remaining-=n
                            view=view[n:]
                        sync_file(f)
                require(not view and next(chunks,None)is None,"Unexpected fragment data")
                continue
            with (folder/s.file).open("r+b") as f:
                f.seek(s.offset)
                pending=s.size
                for block in content:
                    pending-=len(block)
                    require(pending>=0,"Unexpected additional storage")
                    f.write(block)
                require(pending==0,"Storage extent changed")
                sync_file(f)

    def write(self, folder, edits):
        """Write a new, separate tree. Caller supplies a new, empty directory."""
        self._copy(folder)
        self._direct_write(folder, edits)

    def verify_copy(self, other, edits):
        require((self.entry, self.format, self.schema(), set(self.files)) ==
                (other.entry, other.format, other.schema(), set(other.files)), "Output schema drift")
        for name in edits:
            if hasattr(edits,"blocks") and other.slot(name).offset is not None:
                from .streaming import stride
                for actual,expected in zip(other.blocks(name,stride(other.slot(name))),edits.blocks(name),strict=True):
                    require(actual==expected,f"Reload mismatch at {name}")
            else:
                require(other.raw(name) == edits[name], f"Reload mismatch at {name}")
        if self.direct:
            self._verify_bytes(other, edits)
        else:
            for name in self.slots.keys() - edits.keys():
                if self.slot(name,edit=False).offset is not None:
                    for a,b in zip(self.blocks(name),other.blocks(name),strict=True):
                        require(a==b,f"Unexpected change in {name}")
                else:
                    require(sha(self.raw(name)) == sha(other.raw(name)), f"Unexpected change in {name}")
            self.verify_container(other, edits)

    def verify_container(self, other, edits):
        pass

    def _verify_bytes(self, other, edits, skip=(),extra=()):
        # Compare every untouched byte, including headers, alignment and sidecars.
        regions = {}
        for key,start,n in extra:
            regions.setdefault(key,[]).append((start,n))
        for name in edits:
            s = self.slot(name)
            for file,offset,size in self.segments(s):
                regions.setdefault(file, []).append((offset,size))
        for name in self.files.keys() - set(skip):
            f1, f2 = self.files[name], other.files[name]
            size = f1.stat().st_size
            require(f2.stat().st_size == size, f"{name} changed size")
            from .progress import measure
            count=size-sum(n for _,n in regions.get(name,[]))
            require(count>=0,"Overlapping or out-of-bounds copy regions")
            with f1.open("rb") as a, f2.open("rb") as b,measure("Comparing untouched bytes",count)as done:
                here = 0
                for offset, length in sorted(regions.get(name, [])) + [(size, 0)]:
                    require(here<=offset<=size-length,"Invalid copy verification extent")
                    while here < offset:
                        n = min(4 << 20, offset-here)
                        v = a.read(n)
                        require(len(v) == n and b.read(n) == v, f"Unplanned byte change in {name}")
                        here += n
                        done(n)
                    here = offset + length
                    a.seek(here)
                    b.seek(here)
