"""A single-session virtual workspace for the offline WebAssembly application.

The worker alone owns the drive. Accept files explicitly selected by the user.
Project actions, checkpoints, grading and export use the desktop Studio code.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import workspace
from .common import as_int, canonical, inside, is_link, keys, loads, require
from .studio import Studio, decode_forms

IMPORT_BYTES = 128 << 20
IMPORT_FILES = 8192
MAX_UNPACKED = 384 << 20
MAX_WORKSPACE_ZIP = 384 << 20
READ_ONLY = frozenset(
    "inventory open status format_json evidence parity repeat_setup audit_grades window inspect diff chain preview density recovery verify preset challenge signals_check rescue_check transmission compatibility forecast".split()
)


class BrowserDrive:
    """Own a completely separate in-memory workspace until the user saves a snapshot."""

    def __init__(self, root):
        self.root = Path(root).absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        require(
            not is_link(self.root) and not list(self.root.iterdir()),
            "Use a private empty drive",
        )
        self.studio = Studio(self.root / "Workspace")
        self.inbox = self.root / "Incoming"
        self.inbox.mkdir()
        self.outbox = self.root / "Download"
        self.outbox.mkdir()
        self.generation = 0
        self.saved = 0

    def _slots(self):
        inputs = self.studio.inputs
        return {
            "folder": str(self.studio.root),
            "import_bytes": IMPORT_BYTES,
            "import_files": IMPORT_FILES,
            "archive_bytes": MAX_WORKSPACE_ZIP,
            "workspace_bytes": MAX_UNPACKED,
            "generation": self.generation,
            "saved": self.saved,
            "can_open": not self.generation
            and not any(inputs.iterdir())
            and not any(self.studio.projects.iterdir()),
            "input_files": sum(p.is_file() for p in inputs.rglob("*")),
        }

    def _inputs(self, entries):
        """Validate all pairs before moving any file. No existing name is replaceable."""
        require(
            type(entries) is list and 0 < len(entries) <= IMPORT_FILES,
            "Choose an input group within the file limit",
        )
        paths = {}
        for name, _source, size in workspace._walk(self.studio.inputs, workspace=False):
            paths[workspace._unique(name)] = (name, size is None)
        pairs = []
        dirs = set()
        size = 0
        for i, row in enumerate(entries):
            keys(row, ["name", "size"])
            name = workspace._valid(row["name"], root=False)
            src = inside(self.inbox, str(i))
            length = as_int(row["size"], "file size")
            size += length
            require(
                size <= IMPORT_BYTES and src.stat().st_size == length,
                "Input group is too large or incomplete",
            )
            parts = name.split("/")
            for count in range(1, len(parts)):
                parent = "/".join(parts[:count])
                key = workspace._unique(parent)
                if key in paths:
                    require(
                        paths[key] == (parent, True), "Ambiguous input folder " + parent
                    )
                else:
                    paths[key] = (parent, True)
                    dirs.add(parent)
            key = workspace._unique(name)
            require(key not in paths, "Name already used in Inputs " + name)
            paths[key] = (name, False)
            pairs.append((src, self.studio.inputs / name))
        require(len(paths) <= workspace.MAX_ENTRIES, "Too many input paths")
        used = sum(p.stat().st_size for p in self.studio.root.rglob("*") if p.is_file())
        require(
            used + size <= MAX_UNPACKED,
            "Not enough room to save this workspace. Use desktop Workshop.",
        )
        created = []
        moved = []
        try:
            for name in sorted(dirs, key=lambda k: k.count("/")):
                path = self.studio.inputs / name
                path.mkdir()
                created.append(path)
            for src, dest in pairs:
                require(
                    not dest.exists() and not is_link(dest),
                    "Input appeared while adding files",
                )
                os.rename(src, dest)
                moved.append(dest)
        except BaseException:
            for p in reversed(moved):
                p.unlink(missing_ok=True)
            for p in reversed(created):
                p.rmdir()
            raise
        self.generation += 1
        return dict(added=len(pairs), bytes=size)

    def _resume(self, pin):
        require(
            self._slots()["can_open"], "Open the saved workspace in a new, empty tab"
        )
        archive = inside(self.inbox, "0")
        require(
            archive.stat().st_size <= MAX_WORKSPACE_ZIP,
            "Use desktop Workshop for this archive",
        )
        # Restore off-path. Keep the old empty drive ready on any failure.
        dest = self.root / "Loaded"
        result = workspace.restore(archive, dest, sha256=pin, max_bytes=MAX_UNPACKED)
        try:
            candidate = Studio(dest)
            expected = set(result["projects"])
            actual = {
                p["name"] for p in candidate.run({"action": "inventory"})["projects"]
            }
            require(expected == actual, "Workspace contains an unreadable project")
            self.studio = candidate
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        self.generation += 1
        self.saved = self.generation
        return result

    def _downloads(self):
        rows = {}
        for project in self.studio.run({"action": "inventory"})["projects"]:
            name = project["name"]
            base = inside(self.studio.projects, name, file=False)
            for group in (
                "exports",
                "restored",
                "reports",
                "updates",
                "branches",
                "transfers",
                "signals",
                "training",
            ):
                folder = inside(base, group, file=False)
                if not folder.is_dir():
                    continue
                for entry in sorted(folder.iterdir()):
                    if (
                        is_link(entry)
                        or not entry.is_dir()
                        or entry.name.startswith(".")
                    ):
                        continue

                    def register(item, kind, *, group=group, entry=entry, name=name):
                        key = item.relative_to(self.studio.root).as_posix()
                        rows[key] = dict(
                            key=key,
                            project=name,
                            group=group,
                            title=entry.name,
                            kind=kind,
                        )

                    if group == "exports" and (entry / "model").is_dir():
                        register(entry / "model", "model")
                    register(entry, "private")
        location = inside(self.studio.root, "Recovered", file=False)
        if location.is_dir():
            for p in sorted(location.iterdir()):
                if not is_link(p) and p.is_dir() and not p.name.startswith("."):
                    key = p.relative_to(self.studio.root).as_posix()
                    rows[key] = dict(
                        key=key,
                        project="Recovered",
                        group="original",
                        title=p.name,
                        kind="private",
                    )
        return rows

    def _send(self, key):
        path = self.outbox / "output.zip"
        require(not path.exists(), "A previous download is still pending")
        if key == "workspace":
            result = workspace.save(self.studio.root, path, max_bytes=MAX_UNPACKED)
            require(
                path.stat().st_size <= MAX_WORKSPACE_ZIP,
                "Workspace ZIP exceeds the browser limit",
            )
            return dict(
                filename="Private-Workshop-" + str(self.generation) + ".workspace.zip",
                sha256=result["sha256"],
                bytes=path.stat().st_size,
                files=result["files"],
                private=True,
                generation=self.generation,
            )
        item = self._downloads().get(key)
        require(item, "Unknown project output")
        folder = inside(self.studio.root, key, file=False)
        require(folder.is_dir(), "Output is not a folder")
        result = workspace._download(folder, path)
        suffix = "-model" if item["kind"] == "model" else "-private-" + item["group"]
        return dict(
            result,
            filename=item["project"] + "-" + item["title"] + suffix + ".zip",
            private=item["kind"] != "model",
        )

    def run(self, data):
        """Work with JSON messages only. The bridge controls staging paths and runtime options."""
        require(
            type(data) is dict and type(data.get("action")) is str, "Expected an action"
        )
        data = decode_forms(data)
        action = data["action"]
        if action == "drive":
            return dict(self._slots(), downloads=list(self._downloads().values()))
        if action == "import":
            keys(data, ["action", "entries"])
            return self._inputs(data["entries"])
        if action == "resume_workspace":
            keys(data, ["action"], ["sha256"])
            return self._resume(data.get("sha256"))
        if action == "download":
            keys(data, ["action", "key"])
            return self._send(data["key"])
        if action == "confirm_saved":
            keys(data, ["action", "generation"])
            require(
                as_int(data["generation"]) == self.generation,
                "A newer change has not been saved",
            )
            self.saved = self.generation
            return self._slots()
        if action == "exercise":
            raise ValueError("Run this example in a separate worker")
        if action == "shutdown":
            return dict(closed=True)
        val = data.get("runtime")
        if isinstance(val, dict):
            require(
                val.get("type") in ("dense", "onnx-web"),
                "This browser supports dense layers and ONNX Runtime Web. Use desktop Workshop for other engines.",
            )
        # A failed multi-step campaign can still have completed checkpoints.
        if action not in READ_ONLY and not (
            action == "lora"
            and isinstance(data.get("plan"), dict)
            and data["plan"].get("preview") is True
        ):
            self.generation += 1
        result = self.studio.run(data)
        if action == "inventory":
            result["browser"] = self._slots()
        return result

    def dispatch(self, raw):
        """Pass plain JSON through the foreign-function interface, never a dynamically formed expression."""
        try:
            result = self.run(loads(raw))
            item = dict(
                result=result, drive=dict(generation=self.generation, saved=self.saved)
            )
            return canonical(item).decode()
        except Exception as error:
            return canonical(
                dict(
                    error=str(error)[:1500] or type(error).__name__,
                    drive=dict(generation=self.generation, saved=self.saved),
                )
            ).decode()
