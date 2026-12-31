"""Exact LID1 ⇄ LID2 compiler. Sparse byte offsets and dense 256-bit membership maps."""
from __future__ import annotations
import io
import struct
import zlib

def insist(ok, detail):
    if not ok:
        raise ValueError(detail)

def read_exact(s, n):
    insist(0 <= n <= 128 * 1024 * 1024, 'invalid length')
    b = s.read(n)
    insist(len(b) == n, 'truncated table')
    return b

def pack32(*a):
    return struct.pack('<' + 'I' * len(a), *a)

def u32(s):
    return struct.unpack('<I', read_exact(s, 4))[0]

def transcode(data, encode):
    expected = b'LID1' if encode else b'LID2'
    insist(data[:4] == expected, 'wrong model version')
    if not encode:
        insist(len(data) > 16 and pack32(zlib.crc32(data[:-4])) == data[-4:], 'bad CRC')
        data = data[:-4]
    s = io.BytesIO(data)
    s.seek(4)
    n, k = (u32(s), u32(s))
    insist(1 <= n <= 256 and 1 <= k <= 8, 'invalid model dimensions')
    out = bytearray((b'LID2' if encode else b'LID1') + pack32(n, k))
    codes = set()
    stats = {'rows': 0, 'dense_pages': 0, 'sparse_pages': 0, 'sparse_offsets': 0, 'tables': n * k, 'languages': n, 'orders': k}
    for _ in range(n):
        code = read_exact(s, 2)
        insist(code.isalpha() and code.islower() and (code not in codes), 'language ID')
        codes.add(code)
        out += code
        for _ in range(k):
            count = u32(s)
            insist(count <= 5000000, 'table too large')
            out += pack32(count)
            stats['rows'] += count
            if encode:
                pages = {}
                prev = -2147483649
                for key, in struct.iter_unpack('<i', read_exact(s, count * 4)):
                    insist(key > prev, 'nonincreasing keys')
                    pages.setdefault(key >> 8, bytearray()).append(key & 255)
                    prev = key
                out += pack32(len(pages))
                out += struct.pack('<' + str(len(pages)) + 'i', *pages)
                out += bytes((len(x) - 1 for x in pages.values()))
                for offsets in pages.values():
                    if len(offsets) < 32:
                        out += offsets
                        stats['sparse_pages'] += 1
                        stats['sparse_offsets'] += len(offsets)
                    else:
                        mask = sum((1 << i for i in offsets))
                        out += mask.to_bytes(32, 'little')
                        stats['dense_pages'] += 1
            else:
                m = u32(s)
                insist(m <= count and count <= m * 256, 'invalid directory count')
                keys = struct.unpack('<' + str(m) + 'i', read_exact(s, m * 4))
                sizes = read_exact(s, m)
                insist(sum(sizes) + m == count, 'directory coverage')
                prev = -8388609
                for key, ns in zip(keys, sizes, strict=True):
                    insist(prev < key < 8388608, 'bad key order')
                    prev = key
                    if ns < 31:
                        offsets = read_exact(s, ns + 1)
                        insist(all((a < b for a, b in zip(offsets, offsets[1:]))), 'unsorted offsets')
                        stats['sparse_pages'] += 1
                        stats['sparse_offsets'] += len(offsets)
                    else:
                        mask = int.from_bytes(read_exact(s, 32), 'little')
                        insist(mask.bit_count() == ns + 1, 'wrong dense count')
                        offsets = [i for i in range(256) if mask >> i & 1]
                        stats['dense_pages'] += 1
                    out += struct.pack('<' + str(ns + 1) + 'i', *(key * 256 + o for o in offsets))
            out += read_exact(s, count)
    insist(not s.read(1), 'unconsumed bytes')
    if encode:
        out += pack32(zlib.crc32(out))
    return (bytes(out), stats)

__all__ = ['pack32', 'u32', 'transcode']
