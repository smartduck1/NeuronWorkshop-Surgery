"""Shared integrity, numeric validation and local I/O for the portable workbench."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Any


class WorkshopError(ValueError):
    """An invalid or unsupported operation. Leave the input intact."""


def require(condition, message):
    if not condition:
        raise WorkshopError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid(token):
    raise WorkshopError(f"Nonfinite JSON number {token}")


def loads(data):
    def finite(token):
        value = float(token)
        return value if math.isfinite(value) else _invalid(token)
    return json.loads(data, object_pairs_hook=_object, parse_constant=_invalid, parse_float=finite)


def load(path, *, limit=64 << 20):
    with Path(path).open("rb") as f:
        content = f.read(limit + 1)
    require(len(content) <= limit, "Oversized JSON document")
    return loads(content)


def canonical(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def pretty(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(canonical(obj))


def check_digest(key):
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "Expected a full SHA-256 ID")
    return key


def hashfile(path):
    if Path(path).stat().st_size>=32<<20:
        from .progress import fingerprint
        return fingerprint(path)
    obj = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(4 << 20):
            obj.update(data)
    return obj.hexdigest()


def name_ok(value, label="name"):
    require(isinstance(value, str) and 0 < len(value) <= 4096
            and not any(ord(c) < 32 or ord(c) == 127 for c in value), f"Invalid {label}")
    return value


def as_int(n, what="value", minimum=0, maximum=None):
    require(type(n) is int and n >= minimum and (maximum is None or n <= maximum),
            f"Invalid {what} (integer >= {minimum} required)")
    return n


def number(n, what="value"):
    require(type(n) in (int, float) and abs(n) <= 1.7976931348623157e308 and math.isfinite(n),
            f"Expected finite {what}")
    return float(n)


def shape_ok(shape):
    require(isinstance(shape, (list, tuple)) and len(shape) <= 32, "Invalid tensor shape")
    for d in shape:
        as_int(d, "dimension", maximum=2**63-1)
    require(math.prod(max(d, 1) for d in shape) < 2**63, "Oversized tensor")
    return tuple(shape)


def keys(data, required=(), optional=(), *, label="object"):
    require(type(data) is dict, f"Expected {label}")
    must = set(required)
    missing = must - data.keys()
    extra = data.keys() - must - set(optional)
    require(not missing, f"Missing {label} fields {sorted(missing)}")
    require(not extra, f"Unknown {label} fields {sorted(extra)}")
    return data


def is_link(p: Path):
    # Junctions are reparse points on Windows, including older Python versions.
    return p.is_symlink() or (bool(getattr(p.lstat(), "st_file_attributes", 0) & 1024)
                              if os.name == "nt" and p.exists() else False)


def relative(name):
    """Check a portable slash-separated relative path, even on a non-Windows host."""
    name_ok(name, "file path")
    parts = name.split("/")
    require(not set(parts) & {"", ".", ".."} and not re.search(r'[\\:*?"<>|]', name)
            and all(p == p.rstrip(". ") and not re.fullmatch(
                r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p, re.I) for p in parts)
            and not PureWindowsPath(name).drive, f"Unsafe model path {name!r}")
    return name


def inside(root, name, *, file=True):
    base = Path(root).resolve(strict=True)
    require(base.is_dir(), "Expected a directory")
    loc = base
    for part in relative(name).split("/"):
        loc = loc / part
        require(not is_link(loc), f"Refusing a linked path inside input {name!r}")
    require(loc.resolve().is_relative_to(base), "Path escapes its directory")
    if file:
        require(loc.is_file(), f"Missing model input {name!r}")
    return loc


def sync_file(f):
    f.flush()
    os.fsync(f.fileno())


def sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _move_exclusive(temp, target):
    """Move a completed file or directory with an OS no-replace primitive.

    False means the host or filesystem has no such operation. All other
    errors, including an existing destination, are propagated.
    """
    import errno
    import sys
    if sys.platform == "emscripten":
        # The browser edition owns a private, synchronous MEMFS in one worker.
        # This branch is for that in-memory filesystem, never for a mounted host path.
        if target.exists() or is_link(target):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(target))
        os.rename(temp, target)
        return True
    if os.name == "nt":
        os.rename(temp, target)
        return True
    if sys.platform not in ("linux", "darwin"):
        return False
    try:
        import ctypes as c
        lib = c.CDLL(None, use_errno=True)
        fn = lib.renameat2 if sys.platform == "linux" else lib.renamex_np
    except (ImportError, AttributeError, OSError):
        return False
    a, b = (os.fsencode(os.path.abspath(x)) for x in (temp, target))
    if b"\0" in a or b"\0" in b:
        raise ValueError("Embedded NUL in output path")
    fn.restype = c.c_int
    if sys.platform == "linux":
        # Linux uapi/linux/fs.h, RENAME_NOREPLACE. Both paths are absolute.
        fn.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_char_p, c.c_uint]
        result = fn(-100, a, -100, b, 1)
    else:
        # XNU bsd/sys/stdio.h, RENAME_EXCL.
        fn.argtypes = [c.c_char_p, c.c_char_p, c.c_uint]
        result = fn(a, b, 4)
    if result == 0:
        return True
    code = c.get_errno()
    if code in {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
        return False
    raise OSError(code, os.strerror(code), os.fspath(target))


def publish_file(temp, target):
    """Commit a completed regular file to a fresh name, always on the same filesystem.

    May consume the staging file. Keep it in a temporary folder or clean up
    using missing_ok=True. On hosts without a no-replace rename, use an
    exclusive hard link. Never open an existing destination for writing.
    """
    temp, target = Path(temp), Path(target)
    require(temp.is_file() and not is_link(temp), "Expected a regular staging file")
    if not _move_exclusive(temp, target):
        try:
            os.link(temp, target)
        except (AttributeError, NotImplementedError) as err:
            raise WorkshopError("Choose a filesystem with an exclusive rename or hard links") from err


def write_new(path, data):
    """Never replace an earlier result. Caller uses publish_dir for multi-file commits."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    with path.open("xb") as f:
        f.write(data)
        sync_file(f)


def json_new(path, data):
    write_new(path, pretty(data))


@contextlib.contextmanager
def publish_dir(dest):
    """Reserve a sibling lock, build off-path, and rename only after successful verification."""
    dest = Path(dest).absolute()
    require(not dest.exists() and not is_link(dest), f"Output already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock = dest.with_name(f".{dest.name}.writing")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise WorkshopError(f"Reservation exists at {lock}. Inspect interrupted work before retrying.") from exc
    tmp = None
    try:
        require(not dest.exists() and not is_link(dest), f"Output already exists: {dest}")
        tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".nw-partial-"))
        yield tmp
        require(not dest.exists() and not is_link(dest), f"Output appeared while writing: {dest}")
        sync_dir(tmp)
        if not _move_exclusive(tmp, dest):
            # The reservation excludes competing Workshop writers.
            require(not dest.exists() and not is_link(dest), "Destination appeared while writing")
            tmp.rename(dest)
        tmp = None
        sync_dir(dest.parent)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        lock.rmdir()


def optional(module, extra):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise WorkshopError(f"Install the {extra} extra to use {module} ({exc})") from exc
