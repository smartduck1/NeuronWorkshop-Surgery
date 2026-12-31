"""Compact encoding of exact coordinate before/after bytes. No executable data."""

from __future__ import annotations
import struct, sys, zlib
import numpy as np
import torch
from .object_store import require

_MAGIC = b"NWC1"
_HEADER = struct.Struct("<4sBBBBQQQ")
_DT = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _locations(idx):
    """Choose a consecutive range, small gaps or a bounded bitmap."""
    a = idx.numpy()
    start = int(a[0])
    span = int(a[-1]) - start + 1
    if span == len(a):
        return start, span, 0, b""
    gaps = np.diff(a)
    peak = int(gaps.max())
    size = next(b for b in (1, 2, 4, 8) if peak < 1 << (b * 8))
    if (span + 7) // 8 < size * len(gaps):
        bits = np.zeros((span + 7) // 8, dtype=np.uint8)
        off = a - start
        np.bitwise_or.at(bits, off // 8, (1 << (off % 8)).astype(np.uint8))
        return start, span, 3, bits.tobytes()
    return start, span, size, gaps.astype(f"<u{size}").tobytes()


def pack(index, before, after):
    """Cost-select between whole bytes and byte-plane differences, exactly reversible."""
    require(
        sys.byteorder == "little" and before.dtype in _DT and before.dtype == after.dtype,
        "unsupported cell dtype or byte order",
    )
    first, span, kind, gaps = _locations(index)
    n = len(before)
    b = before.view(torch.uint8).numpy().reshape(n, -1)
    a = after.view(torch.uint8).numpy().reshape(n, -1)

    def header(flag, compressed):
        return _HEADER.pack(_MAGIC, _DT.index(before.dtype), kind, flag, compressed, n, first, span)

    raw = gaps + b.tobytes() + a.tobytes()
    best = header(0, 0) + raw
    # Avoid quadratic search, heavyweight codecs and huge worksets.
    if 48 <= len(raw) <= 16 * 1024**2:
        for mode in (0, 1, 2):
            stream = (
                raw
                if not mode
                else gaps + b.T.tobytes() + (a ^ b if mode == 1 else a - b).T.tobytes()
            )
            alt = header(mode, 1) + zlib.compress(stream, level=3)
            if len(alt) < len(best):
                best = alt
        # Quantized matrices and repeated assignments often have a small
        # alphabet of before/after pairs. Keep the actual bytes in a table.
        if 64 <= n <= 524288:
            pairs = np.concatenate((b, a), axis=1).view(f"V{b.shape[1] * 2}").reshape(-1)
            if len(np.unique(pairs[:2048])) <= 256:
                table, indices = np.unique(pairs, return_inverse=True)
                if len(table) <= 256:
                    stream = gaps + table.tobytes() + indices.astype(np.uint8).tobytes()
                    alt = header(3, 1) + bytes([len(table) - 1]) + zlib.compress(stream, level=3)
                    if len(alt) < len(best):
                        best = alt
    return best


def _decode(data, want, compressed):
    if compressed:
        try:
            m = zlib.decompressobj()
            data = m.decompress(data, want + 1)
            require(
                m.eof and not m.unused_data and not m.unconsumed_tail,
                "truncated, overlong or appended cell data",
            )
        except zlib.error as e:
            raise ValueError("invalid compressed cell data") from e
    require(len(data) == want, "cell byte count mismatch")
    return data


def is_packed(raw):
    return raw[:4] == _MAGIC


def unpack(raw, weight, limit):
    """Validate dimensions and the exact uncompressed byte budget before decoding."""
    require(sys.byteorder == "little" and len(raw) >= _HEADER.size, "truncated cell header")
    marker, dtype, kind, mode, compressed, n, first, span = _HEADER.unpack_from(raw)
    require(
        marker == _MAGIC
        and dtype < len(_DT)
        and _DT[dtype] == weight.dtype
        and kind in (0, 1, 2, 3, 4, 8)
        and mode in (0, 1, 2, 3)
        and compressed in (0, 1),
        "invalid cell header",
    )
    require(
        0 < n <= span and first + span <= weight.numel() and ((n == span) == (kind == 0)),
        "invalid cell span",
    )
    width = weight.element_size()
    nloc = (span + 7) // 8 if kind == 3 else kind * (n - 1)
    pos = _HEADER.size
    want = nloc + 2 * width * n
    if mode == 3:
        require(len(raw) > pos and raw[pos] < n, "bad dictionary size")
        count = raw[pos] + 1
        pos += 1
        want = nloc + count * width * 2 + n
    require(
        type(limit) is int and 0 < want <= limit and (8 + 2 * width) * n <= limit,
        "expanded patch exceeds byte limit",
    )
    data = _decode(raw[pos:], want, compressed)
    if kind == 0:
        idx = torch.arange(first, first + n, dtype=torch.long)
    elif kind == 3:
        require(nloc < 8 * n, "oversized location bitmap")
        bits = np.unpackbits(np.frombuffer(data, count=nloc, dtype=np.uint8), bitorder="little")
        require(
            int(bits.sum()) == n and bits[0] and bits[span - 1] and not bits[span:].any(),
            "invalid location bitmap",
        )
        idx = torch.from_numpy(np.flatnonzero(bits[:span]).astype(np.int64)) + first
    else:
        gaps = np.frombuffer(data, dtype=f"<u{kind}", count=n - 1)
        require(n > 1 and gaps.min() > 0 and int(gaps.max()) < span, "invalid index gaps")
        idx = torch.empty(n, dtype=torch.long)
        idx[0] = first
        idx[1:] = torch.from_numpy(gaps.astype(np.int64)).cumsum(0) + first
        require(
            int(idx[-1]) == first + span - 1 and bool((idx[1:] > idx[:-1]).all()), "index overflow"
        )
    values = np.frombuffer(data, dtype=np.uint8, offset=nloc)
    if mode == 3:
        loc = values[-n:]
        require(int(loc.max()) < count, "invalid cell dictionary address")
        pairs = values[:-n].reshape(count, 2, width)[loc]
        b, a = pairs[:, 0], pairs[:, 1]
    elif mode:
        b, d = values.reshape(2, width, n)
        b = b.T.copy()
        a = (b ^ d.T) if mode == 1 else (b + d.T)
    else:
        b, a = values.reshape(2, n, width).copy()

    def tensor(v):
        return torch.from_numpy(np.ascontiguousarray(v)).reshape(-1).view(weight.dtype)

    return idx, tensor(b), tensor(a)
