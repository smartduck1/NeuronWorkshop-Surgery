"""Reversible, hash-bound XOR patches for safetensors with identical payload layouts."""

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from safetensors import safe_open
from wsp_factors import digest, new_file

MAGIC = b"WSPXOR\0\1"
CHUNK = 1 << 20
LIMIT = 16 << 20


def read_exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated data")
    return data


def header(f):
    raw = read_exact(f, 8)
    n = struct.unpack("<Q", raw)[0]
    if not 0 < n <= LIMIT:
        raise ValueError("Header size out of range")
    buf = read_exact(f, n)
    obj = json.loads(buf)
    obj.pop("__metadata__", None)
    return raw + buf, obj


def xor(a, b):
    return np.bitwise_xor(np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)).tobytes()


def validate(path):
    with safe_open(str(path), framework="pt") as f:
        if not f.keys():
            raise ValueError("Empty adapter")


def pack(original, target, out):
    validate(original)
    validate(target)
    with (
        open(original, "rb") as a,
        open(target, "rb") as b,
        new_file(out) as temp,
        open(temp, "wb") as dst,
    ):
        ha, ka = header(a)
        hb, kb = header(b)
        if ka != kb:
            raise ValueError("Different tensor layout")
        dst.write(MAGIC + bytes.fromhex(digest(original)) + bytes.fromhex(digest(target)) + ha + hb)
        while block := a.read(CHUNK):
            diff = xor(block, read_exact(b, len(block)))
            data = zlib.compress(diff, 9) if diff.count(0) != len(diff) else b""
            dst.write(struct.pack("<I", len(data)))
            dst.write(data)
        if b.read(1):
            raise ValueError("Unequal payloads")
    return Path(out).stat().st_size


def apply(source, patch, out):
    validate(source)
    with open(source, "rb") as a, open(patch, "rb") as f, new_file(out) as temp:
        if read_exact(f, len(MAGIC)) != MAGIC:
            raise ValueError("Unknown patch")
        hashes = [read_exact(f, 32) for _ in range(2)]
        headers = [header(f) for _ in range(2)]
        h = bytes.fromhex(digest(source))
        if h not in hashes:
            raise ValueError("Wrong source SHA-256")
        side = hashes.index(h)
        if headers[0][1] != headers[1][1] or header(a) != headers[side]:
            raise ValueError("Invalid layout")
        sha = hashlib.sha256()
        with open(temp, "wb") as b:

            def write(data):
                sha.update(data)
                b.write(data)

            write(headers[1 - side][0])
            while block := a.read(CHUNK):
                n = struct.unpack("<I", read_exact(f, 4))[0]
                if n > CHUNK + 4096:
                    raise ValueError("Block too large")
                if n:
                    decode = zlib.decompressobj()
                    data = decode.decompress(read_exact(f, n), len(block) + 1)
                    if not decode.eof or len(data) != len(block) or decode.unused_data:
                        raise ValueError("Invalid patch block")
                    block = xor(block, data)
                write(block)
        if f.read(1) or sha.digest() != hashes[1 - side]:
            raise ValueError("Output integrity failure")
        validate(temp)
    return sha.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for func, names in [(pack, ("original", "target", "patch")), (apply, ("source", "patch", "out"))]:
        s = sub.add_parser(func.__name__)
        for name in names:
            s.add_argument(name, type=Path)
        s.set_defaults(run=func, fields=names)
    a = p.parse_args()
    print(a.run(*(getattr(a, k) for k in a.fields)))
