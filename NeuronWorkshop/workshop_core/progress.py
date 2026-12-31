"""Observe long, bounded disk passes and verify multiple hashes without extra reads.

Use 'with observe(callback)' around a project operation. The callback receives
progress snapshots or None at the end of a phase. Only local byte counts,
phase names and timing leave the loop. No filenames or weights are sent.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
from pathlib import Path
import shutil
import sys
import time
import zlib

from .common import as_int, require

_CHUNK = 4 << 20
_PARALLEL = 32 << 20
_listener = ContextVar("workshop_progress", default=None)


@contextmanager
def observe(callback):
    """Observe this calling context. Nested callers regain the previous listener on exit."""
    require(callable(callback), "Provide a callable for progress")
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


@contextmanager
def measure(phase, total):
    """Report completed bytes. A missing observer has no effect on execution."""
    caller = _listener.get()
    if caller is None:
        yield lambda n: None
        return
    started = time.monotonic()
    completed = 0

    def advance(n):
        nonlocal completed
        completed += n
        elapsed = time.monotonic() - started
        rate = completed / elapsed / (1 << 20) if elapsed > 0.01 else None
        caller(
            dict(
                phase=phase,
                bytes=completed,
                total=total,
                elapsed=round(elapsed, 3),
                mib_per_s=None if rate is None else round(rate, 2),
            )
        )

    try:
        advance(0)
        yield advance
    finally:
        caller(None)


class _CRC32:
    def __init__(self):
        self.value = 0

    def update(self, data):
        self.value = zlib.crc32(data, self.value)

    def digest(self):
        return self.value.to_bytes(4, "little")


def _verify_sections(segments, size, width=32):
    pos = 0
    for start, n, expected, tag in segments:
        require(
            pos <= as_int(start)
            and as_int(n, minimum=1) <= size - start
            and isinstance(expected, bytes)
            and len(expected) == width,
            "Invalid or overlapping checksum extent",
        )
        if start > pos:
            yield start - pos, None, ""
        yield n, expected, tag
        pos = start + n
    if pos < size:
        yield size - pos, None, ""


def fingerprint(
    path, *, sections=(), threaded=True, phase="Checking file", section_hash="sha256"
):
    """Verify ordered (offset, size, raw SHA-256, label) extents and return the complete SHA-256.

    Set section_hash="crc32" for ordered little-endian 4-byte ZIP checksums.
    The complete file always uses SHA-256. Large reads use one ordered worker per independent digest. At most three
    chunks await completion. The same immutable chunk feeds both digests.
    """
    path = Path(path)
    before = path.stat()
    size = before.st_size
    require(section_hash in ("sha256", "crc32"), "Unknown checksum algorithm")
    check_fn = _CRC32 if section_hash == "crc32" else hashlib.sha256
    exact = list(_verify_sections(sections, size, 4 if section_hash == "crc32" else 32))
    # A single browser worker cannot spawn Python threads. Run the same
    # bounded hash pipeline synchronously there, including section checks.
    parallel = (
        threaded and size >= _PARALLEL and sys.platform not in ("emscripten", "wasi")
    )
    full = hashlib.sha256()
    pending = deque()
    with (
        path.open("rb") as f,
        measure(phase, size) as done,
        (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-file")
            if parallel
            else nullcontext()
        ) as main,
        (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-section")
            if parallel and any(h for _, h, _ in exact)
            else nullcontext()
        ) as part,
    ):

        def finish():
            a, b, n = pending.popleft()
            a.result()
            if b is not None:
                b.result()
            done(n)

        for length, expected, tag in exact:
            check = check_fn() if expected else None
            while length:
                if len(pending) >= 3:
                    finish()
                data = f.read(min(length, _CHUNK))
                require(data, "Unexpected EOF during checksum verification")
                length -= len(data)
                if main is None:
                    full.update(data)
                    if check is not None:
                        check.update(data)
                    done(len(data))
                else:
                    m = main.submit(full.update, data)
                    local = (
                        part.submit(check.update, data) if check is not None else None
                    )
                    pending.append((m, local, len(data)))
            while pending:
                finish()
            if check is not None:
                require(check.digest() == expected, f"{tag} checksum mismatch")
        require(not f.read(1), "File grew during verification")
    after = path.stat()
    require(
        (before.st_dev, before.st_ino, size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        "File changed during verification",
    )
    return full.hexdigest()


def copy_file(source, output):
    """Copy an ordinary file to an unused path and report progress on a long copy."""
    source = Path(source)
    size = source.stat().st_size
    with source.open("rb") as src, Path(output).open("xb") as dst:
        if size < _PARALLEL or _listener.get() is None:
            shutil.copyfileobj(src, dst, _CHUNK)
        else:
            with measure("Copying model", size) as done:
                while data := src.read(_CHUNK):
                    require(dst.write(data) == len(data), "Short copy")
                    done(len(data))
        require(dst.tell() == size, "File length changed during copy")
    return Path(output)


@contextmanager
def terminal(stream=None, *, enabled=None):
    """Report large files on interactive stderr. JSON output on stdout stays clean."""
    if stream is None:
        stream = sys.stderr
    active = (
        (stream is not None and getattr(stream, "isatty", lambda: False)())
        if enabled is None
        else enabled
    )
    if not active or _listener.get() is not None:
        yield
        return
    when = 0.0
    width = 0

    def update(event):
        nonlocal width, when
        if event is None:
            if width:
                stream.write("\r" + " " * width + "\r")
                stream.flush()
            width = 0
            when = 0.0
            return
        t = time.monotonic()
        if t < when or event["total"] < _PARALLEL or event["elapsed"] < 0.5:
            return
        amount, limit = event["bytes"], event["total"]
        line = f"{event['phase']}  {100 * amount / limit:.1f}%  {amount / (1 << 20):,.0f} / {limit / (1 << 20):,.0f} MiB"
        width = max(width, len(line))
        stream.write("\r" + line.ljust(width))
        stream.flush()
        when = t + 0.25

    with observe(update):
        yield
