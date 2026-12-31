"""Encode and decode weight bytes with reversible shuffling and compression."""
from __future__ import annotations
import hashlib
import struct
import zlib
from pathlib import PurePosixPath
BLOCK = 524288
HEADER = struct.Struct('>4sBII32s')

def checked(name):
    from workshop_core.common import relative
    relative(name)
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or (str(p) != name) or any((c in name for c in '\\:\x00')):
        raise ValueError('Bad relative path')
    return name

def shuffle(x, k):
    if k == 1:
        return x
    return b''.join((x[i::k] for i in range(k)))

def inverse(x, k):
    if k == 1:
        return x
    y = bytearray(len(x))
    cur = 0
    for i in range(k):
        n = (len(x) + k - 1 - i) // k
        y[i::k] = x[cur:cur + n]
        cur += n
    return bytes(y)

def encode(x):
    if not 0 < len(x) <= BLOCK:
        raise ValueError('Bad block length')
    widths = (1, 2, 4, 8) if len(x) >= 32768 else (1,)
    if len(widths) > 1:
        s = b''.join((x[i:i + 4096] for i in [0, len(x) // 2, len(x) - 4096]))
        estimates = {k: len(zlib.compress(shuffle(s, k), 1)) for k in widths}
        k = min(estimates, key=estimates.get)
        if estimates[1] - estimates[k] < 90:
            k = 1
    else:
        k = 1
    enc = zlib.compress(shuffle(x, k), 5)
    if len(enc) >= len(x):
        k, enc = (0, x)
    return HEADER.pack(b'WSP1', k, len(x), len(enc), hashlib.sha256(x).digest()) + enc

def read_exact(f, n):
    a = bytearray()
    while len(a) < n:
        b = f.read(n - len(a))
        if not b:
            raise ValueError('Truncated block')
        a.extend(b)
    return bytes(a)

def decode(f, remaining):
    magic, k, n, m, h = HEADER.unpack(read_exact(f, HEADER.size))
    if magic != b'WSP1' or k not in (0, 1, 2, 4, 8) or n != min(BLOCK, remaining) or (not 1 <= m <= n):
        raise ValueError('Invalid block header')
    data = read_exact(f, m)
    if k:
        c = zlib.decompressobj()
        data = c.decompress(data, n + 1)
        if not c.eof or c.unconsumed_tail or c.unused_data:
            raise ValueError('Invalid block stream')
        data = inverse(data, k)
    if len(data) != n or hashlib.sha256(data).digest() != h:
        raise ValueError('Block mismatch')
    return data

def delta(records, old=None):
    lengths={}
    for row in list(records.values())+list((old or {}).values()):
        validate(row)
        for key,n,k in row["chunks"]:
            if lengths.setdefault(key,n)!=n:raise ValueError("Conflicting block size")
    known = {h for r in (old or {}).values() for h, _, _ in r['chunks']}
    total = 0
    reused = 0
    fresh = 0
    unique = {}
    wire = 0
    for row in records.values():
        total += row['size']
        wire += row['wire']
        for h, n, m in row['chunks']:
            if h in known or h in unique:
                reused += n
            else:
                unique[h] = m
                fresh += n
    if total != reused + fresh:
        raise ValueError('Chunk accounting')
    return dict(raw=total, wire=wire, shared_raw=reused, fresh_raw=fresh, needed_wire=sum(unique.values()), new_blocks=len(unique))

def pack(source, output=None):
    """Measure a file and optionally save its encoded blocks. Both streams get a SHA-256 receipt."""
    from pathlib import Path
    import contextlib
    import tempfile
    from workshop_core.common import is_link, require, sync_file, publish_file

    path = Path(source)
    require(path.is_file() and not is_link(path), "Choose a regular source file")
    plain, wire = hashlib.sha256(), hashlib.sha256()
    size = stored = 0
    chunks = []
    with contextlib.ExitStack() as stack:
        f = stack.enter_context(path.open("rb"))
        if output is not None:
            dest = Path(output)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=dest.parent))) / "blocks"
            writer = stack.enter_context(temp.open("xb"))
        while raw := f.read(BLOCK):
            block = encode(raw)
            if output is not None:
                writer.write(block)
            plain.update(raw)
            wire.update(block)
            chunks.append([hashlib.sha256(raw).hexdigest(), len(raw), len(block)])
            size += len(raw)
            stored += len(block)
        require(chunks, "Empty file")
        if output is not None:
            sync_file(writer)
            writer.close()
            publish_file(temp, dest)
    return dict(size=size,sha256=plain.hexdigest(),wire=stored,wire_sha256=wire.hexdigest(),chunks=chunks)


def validate(row):
    """Check a transport inventory without trusting reported savings."""
    from workshop_core.common import require, as_int, check_digest

    size, wire = as_int(row["size"],minimum=1), as_int(row["wire"],minimum=1)
    check_digest(row["sha256"])
    check_digest(row["wire_sha256"])
    remaining = size
    require(type(row["chunks"])in (tuple,list), "Invalid block list")
    for key,n,k in row["chunks"]:
        check_digest(key)
        require(as_int(n,minimum=1) == min(BLOCK,remaining)
                and HEADER.size < as_int(k) <= n+HEADER.size, "Invalid block dimensions")
        remaining -= n
        wire -= k
    require(remaining == wire == 0,"Transport size mismatch")


def restore(source,record,output):
    """Restore the exact original file from audited blocks into a fresh path."""
    import tempfile
    from pathlib import Path
    from workshop_core.common import is_link,publish_file,sync_file,hashfile,require
    validate(record)
    src,dest = Path(source),Path(output)
    require(src.is_file() and not is_link(src) and src.stat().st_size==record["wire"]
            and hashfile(src)==record["wire_sha256"],"Mismatched transport file")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent)as t:
        tmp=Path(t)/"decoded"
        with src.open("rb")as r,tmp.open("xb")as w:
            for key,n,k in record["chunks"]:
                position=r.tell()
                raw=decode(r,n)
                require(len(raw)==n and hashlib.sha256(raw).hexdigest()==key and r.tell()-position==k,
                        "Invalid block receipt")
                w.write(raw)
            require(not r.read(1),"Extra data")
            sync_file(w)
        require(hashfile(tmp)==record["sha256"],"Restored file mismatch")
        publish_file(tmp,dest)
    return record["sha256"]


__all__ = ["checked", "shuffle", "inverse", "encode", "decode", "pack", "restore", "validate", "delta"]
