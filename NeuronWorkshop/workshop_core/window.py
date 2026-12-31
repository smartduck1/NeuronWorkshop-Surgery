"""Read one short span of logical weights without decoding a complete layer.

This is an ungraded preview. Sparse history files are checked in full. Model
bytes outside the selected ranges are not rehashed. Use Project.verify before
relying on a whole checkpoint. Direct storage needs only the requested blocks.
Virtual containers require a bounded full member read or a direct model export.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .common import as_int, name_ok, require
from .model import Model
from .streaming import _SPAN, _SPARSE, _patch, geometry, section


def _linear(shape, index):
    length = math.prod(shape)
    if type(index) is int:
        return as_int(index, "offset", 0, length - 1)
    require(
        type(index) in (tuple, list) and len(index) == len(shape),
        "Use a linear position or one index per axis",
    )
    result = 0
    for i, n in zip(index, shape):
        result = result * n + as_int(i, "coordinate", 0, n - 1)
    return result


def _physical(model, slot, begin, length, limit):
    if slot.offset is None:
        require(
            slot.size <= limit,
            "Container requires decoding a large member. Export a direct tensor or raise the read budget.",
        )
        raw = model.raw(slot.name)
        require(len(raw) == slot.size, "Wrong virtual member length")
        return raw[begin : begin + length], slot.size
    data = bytearray()
    place = 0
    for key, offset, n in model.segments(slot):
        start = max(place, begin)
        end = min(place + n, begin + length)
        if start < end:
            with model.files[key].open("rb") as f:
                f.seek(offset + start - place)
                part = f.read(end - start)
                require(len(part) == end - start, "Truncated weight fragment")
                data.extend(part)
        place += n
        if place >= begin + length:
            break
    require(len(data) == length, "Incomplete weight segments")
    return bytes(data), len(data)


def _apply(xor, path, row, begin):
    """Validate complete payloads, but materialize only bytes within this interval."""
    end = begin + len(xor)
    with path.open("rb") as f:
        header = f.read(len(_SPARSE))
        if header == _SPARSE:
            h = hashlib.sha256(header)
            last = 0
            while packet := f.read(_SPAN.size):
                require(len(packet) == _SPAN.size, "Truncated sparse record")
                h.update(packet)
                start, n = _SPAN.unpack(packet)
                require(
                    last <= start < row["bytes"] and 0 < n <= row["bytes"] - start,
                    "Invalid sparse extent",
                )
                last = start + n
                while start < last:
                    block = f.read(min(last - start, 1 << 20))
                    require(block, "Truncated sparse payload")
                    h.update(block)
                    a, b = max(begin, start), min(end, start + len(block))
                    if b > a:
                        xor[a - begin : b - begin] ^= np.frombuffer(
                            block, "u1", b - a, a - start
                        )
                    start += len(block)
            require(last and h.hexdigest() == row["xor"], "Damaged sparse payload")
            return "sparse"
    pos = 0
    for chunk in _patch(path, row, 1 << 20):
        a, b = max(begin, pos), min(end, pos + len(chunk))
        if b > a:
            xor[a - begin : b - begin] ^= np.frombuffer(chunk, "u1", b - a, a - pos)
        pos += len(chunk)
    require(pos == row["bytes"], "Truncated dense payload")
    return "streamed"


def _resolve(project, slot, revision, source, begin, details):
    if revision == "base":
        return source
    require(project is not None, "Provide a history for a revision")
    data = np.frombuffer(source, "u1").copy()
    endpoint = None
    overlay = project.overlay(revision)
    for rev, i, row in overlay.by_name.get(slot.name, ()):
        full = len(source) == slot.size
        if endpoint is not None:
            require(endpoint == row["before"], "Broken revision chain")
        if full:
            require(
                hashlib.sha256(data).hexdigest() == row["before"], "Wrong prior tensor"
            )
        kind = _apply(data, project.ledger.payload(rev, i), row, begin)
        details[kind] += 1
        endpoint = row["after"]
        if full:
            require(
                hashlib.sha256(data).hexdigest() == endpoint, "Wrong stored endpoint"
            )
    return data.tobytes()


def _read(source, name, index, count, revision, against, max_bytes):
    from .history import Project
    from .resident import _stamp

    require(isinstance(source, (Model, Project)), "Open a model or tensor project")
    as_int(count, "logical values", 1)
    as_int(max_bytes, "read budget", 1)
    project = source if isinstance(source, Project) else None
    model = source.model if project is not None else source
    slot = model.slot(name_ok(name))
    before = _stamp(model)
    if project is not None:
        require(
            project.source_stamp == before,
            "Input file changed. Reopen the project and verify it.",
        )
    start = _linear(slot.shape, index)
    stop = min(start + count, math.prod(slot.shape))
    unit, width = geometry(slot)
    first = start // unit
    blocks = (stop + unit - 1) // unit - first
    n = blocks * width
    require(
        max(n, blocks * unit * 8) <= max_bytes,
        "Selection exceeds the read budget. Use fewer values.",
    )
    begin = first * width
    original, touched = _physical(model, slot, begin, n, max_bytes)
    local = section(slot, n, first * unit)
    details = dict(sparse=0, streamed=0)

    def fetch(which):
        body = _resolve(project, slot, which, original, begin, details)
        arr = local.decode(body).ravel()
        return arr[start - first * unit : stop - first * unit].copy()

    x = fetch(revision)
    if against is None:
        y = None
    else:
        y = x.copy() if revision == against else fetch(against)
    require(
        len(x) == stop - start and _stamp(model) == before,
        "File changed during preview",
    )
    return slot, start, x, y, touched, details


def read(source, name, index=0, count=32, *, revision="base", max_bytes=64 << 20):
    """Get a private flat array starting at a zero-based coordinate or flat index."""
    return _read(source, name, index, count, revision, None, max_bytes)[2]


def sample(
    source,
    name,
    index=0,
    count=32,
    *,
    revision="base",
    against="base",
    max_bytes=64 << 20,
):
    """Report coordinates and actual stored values on a bounded contiguous interval."""
    slot, start, x, y, touched, details = _read(
        source, name, index, count, revision, against, max_bytes
    )

    def coord(n):
        return list(map(int, np.unravel_index(n, slot.shape)))

    rows = [dict(index=coord(start + i), value=float(v)) for i, v in enumerate(x)]
    if y is not None:
        for r, original in zip(rows, y):
            delta = r["value"] - float(original)
            r.update(
                before=float(original), delta=delta if math.isfinite(delta) else None
            )
    return dict(
        name=name,
        shape=list(slot.shape),
        storage=slot.kind,
        total=math.prod(slot.shape),
        start=start,
        count=len(rows),
        source_bytes=touched,
        tensor_bytes=slot.size,
        access="direct" if slot.offset is not None else "container",
        revision=revision,
        against=against,
        patches=details,
        rows=rows,
        changed=int(np.count_nonzero(y != x)) if y is not None else None,
        note="Local preview of this interval. Whole-checkpoint verification is a separate step.",
    )
