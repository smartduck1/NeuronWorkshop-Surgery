"""Local, content-addressed objects and one crash-safe branch pointer.

Objects are published with an exclusive rename or hard link. A failed update may leave a
valid unreferenced object. It never becomes the active revision on its own.
Digests detect corruption. They do not authenticate an untrusted author.
"""

from __future__ import annotations
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from contextlib import contextmanager


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def token(name):
    require(type(name) is str and re.fullmatch("[a-f0-9]{64}", name), "invalid object name")
    return name


def canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def parse(raw):
    data = json.loads(raw)
    require(isinstance(data, dict) and canonical(data) == raw, "malformed canonical record")
    return data


def _sync(folder):
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Objects:
    def __init__(self, directory, *, limit=512 * 1024**2, create=False):
        self.root = Path(directory)
        require(type(limit) is int and limit >= 256, "invalid object size limit")
        self.limit = limit
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
            (self.root / "objects").mkdir()
            (self.root / "writer.lock").write_bytes(b"1")
        require(
            self.root.is_dir()
            and (self.root / "objects").is_dir()
            and (self.root / "writer.lock").is_file(),
            "incomplete object store",
        )

    @contextmanager
    def exclusive(self):
        """One publishing process. The caller also owns exclusive use of its model."""
        with (self.root / "writer.lock").open("r+b") as f:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                try:
                    yield
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    yield
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def temporary(self, folder, raw):
        require(0 < len(raw) <= self.limit, "object exceeds byte limit")
        name = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                name = Path(f.name)
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            yield name
        finally:
            if name is not None:
                name.unlink(missing_ok=True)

    def file(self, key):
        return self.root / "objects" / token(key)

    def read(self, key):
        p = self.file(key)
        require(not p.is_symlink() and p.is_file(), "missing object")
        with p.open("rb") as f:
            n = os.fstat(f.fileno()).st_size
            require(0 < n <= self.limit, "invalid object length")
            raw = f.read(n + 1)
        require(len(raw) == n and sha256(raw).hexdigest() == key, "corrupt object")
        return raw

    def write(self, raw):
        key = sha256(raw).hexdigest()
        target = self.file(key)
        if target.exists():
            require(self.read(key) == raw, "content collision")
            return key
        with self.temporary(target.parent, raw) as name:
            try:
                from workshop_core.common import publish_file
                publish_file(name, target)
            except FileExistsError:
                require(self.read(key) == raw, "conflicting object")
        _sync(target.parent)
        return key

    def save(self, record):
        return self.write(canonical(record))

    def record(self, key):
        return parse(self.read(key))

    def head(self):
        f = self.root / "HEAD"
        require(
            f.is_file() and not f.is_symlink() and f.stat().st_size == 64, "invalid branch pointer"
        )
        return token(f.read_text(encoding="ascii"))

    def publish(self, key, previous):
        """Under exclusive(), replace HEAD after durable object writes."""
        self.read(key)
        path = self.root / "HEAD"
        if previous is None:
            require(not path.exists(), "HEAD exists")
        else:
            require(self.head() == previous, "another writer advanced the branch")
        with self.temporary(path.parent, token(key).encode("ascii")) as f:
            os.replace(f, path)
        _sync(path.parent)
