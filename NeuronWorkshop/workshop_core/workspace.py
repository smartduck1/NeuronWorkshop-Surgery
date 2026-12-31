"""Verified, private Studio workspace transfers for a browser or desktop.

Only the standard Inputs, Projects and optional Recovered trees participate.
Treat archives as private and trusted. Work with a quiet workspace so every
checkpoint, input, export, report and empty directory moves together.
"""

from __future__ import annotations

import hashlib
import stat
import tempfile
import unicodedata
import zipfile
from pathlib import Path

from .common import (
    as_int,
    canonical,
    check_digest,
    hashfile,
    is_link,
    keys,
    loads,
    publish_dir,
    publish_file,
    relative,
    require,
    sync_dir,
    sync_file,
)

TYPE = "workshop.workspace.v1"
MEMBERS = ("Inputs", "Projects", "Recovered")
INDEX = "Workspace.index.json"
PREFIX = "Workspace/"
MAX_INDEX = 32 << 20
MAX_ENTRIES = 100000


def _unique(path):
    return unicodedata.normalize("NFC", path).casefold()


def _valid(name, *, root=True):
    name = relative(name)
    parts = name.split("/")
    require(
        len(parts) <= 96 and all(len(x.encode("utf-8")) <= 255 for x in parts),
        "Excessively long archive path",
    )
    require(not root or parts[0] in MEMBERS, "Not a Studio workspace tree")
    require(
        not any(
            v.startswith(".nw-partial-")
            or v.endswith(".writing")
            or v.startswith(".staging-")
            or v == ".writer-active"
            for v in parts
        ),
        "Workspace contains a pending write. Finish the operation before transferring.",
    )
    return name


def _walk(folder, *, workspace=True):
    require(folder.is_dir() and not is_link(folder), "Use a local directory")
    if workspace:
        require(
            all((folder / name).is_dir() for name in MEMBERS[:2]),
            "Expected Workspace with Inputs and Projects",
        )
    tracked = set()
    items = []

    def visit(path):
        for p in sorted(path.iterdir(), key=lambda p: p.name):
            name = _valid(p.relative_to(folder).as_posix(), root=workspace)
            require(
                not is_link(p) and (p.is_dir() or p.is_file()),
                "Unsupported linked or special file " + name,
            )
            mark = _unique(name)
            require(mark not in tracked, "Names collide on another filesystem " + name)
            tracked.add(mark)
            require(len(tracked) <= MAX_ENTRIES, "Too many workspace entries")
            items.append((name, p, None if p.is_dir() else p.stat().st_size))
            if p.is_dir():
                visit(p)

    visit(folder)
    return items


def _check_plan(entries, limit=None):
    require(
        type(entries) is list and 2 <= len(entries) <= MAX_ENTRIES,
        "Invalid workspace entry list",
    )
    paths = {}
    seen = set()
    size = files = 0
    for row in entries:
        keys(row, ["path"], ["size", "sha256"])
        name = _valid(row["path"])
        mark = _unique(name)
        require(mark not in seen, "Repeated or conflicting workspace entry")
        seen.add(mark)
        if "/" in name:
            parent = name.rsplit("/", 1)[0]
            require(
                paths.get(parent) == "dir",
                "Missing directory or conflicting parent " + parent,
            )
        else:
            require("size" not in row, "Studio tree must be a directory")
        if "size" in row:
            size += as_int(row["size"], "unpacked file length")
            check_digest(row.get("sha256"))
            paths[name] = "file"
            files += 1
        else:
            require("sha256" not in row, "Unexpected digest for directory")
            paths[name] = "dir"
    require({"Inputs", "Projects"} <= paths.keys(), "Incomplete workspace")
    require(
        limit is None or size <= as_int(limit, "byte limit", 1),
        "Workspace exceeds unpacked size limit",
    )
    return dict(
        type=TYPE,
        files=files,
        directories=len(paths) - files,
        bytes=size,
        projects=sorted(
            k.split("/")[1]
            for k, v in paths.items()
            if v == "dir" and k.startswith("Projects/") and k.count("/") == 1
        ),
    )


def _entry(z, name, source=None):
    """Deterministic ZIP metadata. Preserve file contents, never executable modes."""
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    if source is None:
        info.external_attr = ((stat.S_IFDIR | 0o755) << 16) | 16
        z.writestr(info, b"")
        return None
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    if type(source) is bytes:
        z.writestr(info, source)
        return None
    total = source.stat().st_size
    info.file_size = total
    h = hashlib.sha256()
    with source.open("rb") as f, z.open(info, "w", force_zip64=total >= 1 << 31) as out:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            out.write(chunk)
    require(info.file_size == total, "Source changed during transfer")
    return h.hexdigest()


def _outside(root, path):
    require(
        not path.resolve().is_relative_to(root.resolve()),
        "Place the ZIP outside its source folder",
    )
    require(not path.exists() and not is_link(path), "Use a new archive filename")
    path.parent.mkdir(exist_ok=True, parents=True)


def _validate_archive(z, limit, destination=None):
    infos = z.infolist()
    require(3 <= len(infos) <= MAX_ENTRIES + 1, "Invalid number of workspace entries")
    for info in infos:
        require(
            info.filename == info.orig_filename
            and not (info.flag_bits & 1)
            and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
            "Invalid archived entry",
        )
        require(
            stat.S_IFMT(info.external_attr >> 16)
            in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG),
            "Links and special files are forbidden",
        )
    ix = infos[-1]
    require(
        ix.filename == INDEX and ix.file_size <= MAX_INDEX,
        "Missing or oversized Workshop workspace index",
    )
    spec = loads(z.read(ix))
    keys(spec, ["type", "entries"])
    require(spec["type"] == TYPE, "Unsupported workspace version")
    entries = spec["entries"]
    summary = _check_plan(entries, limit)
    require(len(entries) == len(infos) - 1, "Workspace index size mismatch")
    for info, row in zip(infos[:-1], entries, strict=True):
        name = row["path"]
        directory = "size" not in row
        require(
            info.filename == PREFIX + name + ("/" if directory else "")
            and info.file_size == row.get("size", 0),
            "Workspace entry disagrees with its index",
        )
        if directory:
            require(not z.read(info), "Expected an empty directory entry")
            if destination is not None:
                (destination / name).mkdir()
            continue
        target = (destination / name).open("xb") if destination is not None else None
        try:
            consumed = 0
            h = hashlib.sha256()
            with z.open(info) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    consumed += len(chunk)
                    require(consumed <= row["size"], "Excess bytes in workspace member")
                    h.update(chunk)
                    if target is not None:
                        target.write(chunk)
            require(
                consumed == row["size"] and h.hexdigest() == row["sha256"],
                "Damaged workspace file " + name,
            )
            if target is not None:
                sync_file(target)
        finally:
            if target is not None:
                target.close()
    return summary


def verify(archive, *, sha256=None, max_bytes=None):
    """Read and hash all workspace entries without creating an extracted copy."""
    path = Path(archive)
    require(path.is_file() and not is_link(path), "Select a workspace ZIP")
    pin = hashfile(path)
    require(
        sha256 is None or check_digest(sha256) == pin,
        "Workspace archive checksum differs",
    )
    with zipfile.ZipFile(path) as z:
        summary = _validate_archive(z, max_bytes)
    require(hashfile(path) == pin, "Workspace changed while verifying")
    return dict(summary, sha256=pin)


def save(folder, archive, *, max_bytes=None):
    """Create and independently read back a portable snapshot of a default Studio workspace."""
    root, target = Path(folder).absolute(), Path(archive).absolute()
    _outside(root, target)
    before = _walk(root)
    if max_bytes is not None:
        require(
            sum(n or 0 for _, _, n in before) <= as_int(max_bytes, "byte limit", 1),
            "Workspace exceeds unpacked size limit",
        )
    entries = []
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "snapshot.zip"
        with zipfile.ZipFile(
            staged, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3
        ) as z:
            for name, path, size in before:
                row = {"path": name}
                if size is None:
                    _entry(z, PREFIX + name + "/")
                else:
                    row.update(size=size, sha256=_entry(z, PREFIX + name, path))
                entries.append(row)
            _check_plan(entries, max_bytes)
            index = canonical(dict(type=TYPE, entries=entries))
            require(len(index) <= MAX_INDEX, "Workspace index is too large")
            _entry(z, INDEX, index)
        with staged.open("r+b") as f:
            sync_file(f)
        summary = verify(staged, max_bytes=max_bytes)
        require(
            before == _walk(root)
            and all(
                size is None or hashfile(path) == row["sha256"]
                for (_, path, size), row in zip(before, entries, strict=True)
            ),
            "Workspace changed while copying",
        )
        publish_file(staged, target)
        sync_dir(target.parent)
    return dict(summary, archive=str(target), private=True)


def restore(archive, folder, *, sha256=None, max_bytes=None):
    """Restore a trusted private snapshot into a fresh directory. No code or model is run."""
    path = Path(archive)
    target = Path(folder).absolute()
    require(path.is_file() and not is_link(path), "Select a workspace ZIP")
    pin = hashfile(path)
    require(
        sha256 is None or check_digest(sha256) == pin,
        "Workspace archive checksum differs",
    )
    with publish_dir(target) as staged:
        with zipfile.ZipFile(path) as z:
            summary = _validate_archive(z, max_bytes, staged)
        require(hashfile(path) == pin, "Archive changed during import")
        _walk(staged)
    return dict(summary, sha256=pin, folder=str(target))


def _download(folder, target):
    """Write a separate browser download of a single requested folder, with no parent directories."""
    root = Path(folder).absolute()
    target = Path(target)
    _outside(root, target)
    entries = _walk(root, workspace=False)
    require(entries, "Folder is empty")
    with zipfile.ZipFile(
        target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for key, p, size in entries:
            _entry(z, key + ("/" if size is None else ""), None if size is None else p)
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None, "Incomplete ZIP output")
    return dict(
        files=sum(n is not None for _, _, n in entries),
        bytes=target.stat().st_size,
        sha256=hashfile(target),
    )


def _separate(project, path):
    for source in (project.root, project.model.path):
        require(
            not Path(path).resolve().is_relative_to(source.resolve()),
            "Place the workspace, scratch folder and ZIP outside the model and history",
        )


def add_project(studio, project, revision, *, name, reports=None):
    """Copy one CLI branch to a new Studio project with optional rechecked reports.

    Reports map names to (evidence, runner settings) pairs. The model and
    its declared files are copied once. Siblings, scripts and undeclared
    sidecars remain outside the workspace. No model or runtime is executed.
    """
    from .archive import ArchiveProject
    from .branch import export_branch
    from .carry import _copy_model, _open
    from .common import json_new, load
    from .evaluation import check_evidence
    from .history import Project
    from .runners import runner_from_config
    from .studio import Studio, _new_children, _sub, _write_result

    require(
        isinstance(studio, Studio) and isinstance(project, (Project, ArchiveProject)),
        "Supply a Studio and a model project",
    )
    dest = _sub(studio.projects, name, new=True)
    _separate(project, dest)
    structural = isinstance(project, ArchiveProject)
    require(
        not getattr(project, "trusted", False) or studio.trusted,
        "Open the destination with matching trust settings",
    )
    project.verify(revision)
    project.verify_base()
    reports = {} if reports is None else reports
    require(type(reports) is dict, "Reports must be a mapping")
    names = set()
    record = []
    with publish_dir(dest) as tmp:
        _new_children(tmp)
        incoming = tmp / "incoming"
        incoming.mkdir()
        _copy_model(project.model, incoming / "model")
        export_branch(project.ledger, revision, incoming / "history")
        item = _open(incoming, structural, project.model.entry, studio.trusted)
        require(item.base_id == project.base_id, "Staged input identity changed")
        item.verify(revision)
        chain = ["base", *[tag for tag, _ in item.ledger.path(revision)]]
        for label, pair in reports.items():
            path = _sub(tmp / "reports", label, new=True)
            require(_unique(label) not in names, "Ambiguous report name")
            names.add(_unique(label))
            require(
                isinstance(pair, (tuple, list)) and len(pair) == 2,
                "Supply the report and runtime settings",
            )
            evidence, runtime = pair
            if isinstance(evidence, (str, Path)):
                evidence = load(evidence, limit=512 << 20)
            payload, score = check_evidence(evidence)
            require(
                payload["base"] == item.base_id
                and payload["revision"] == revision
                and payload["schema"] == item.model.schema()
                and payload["lineage"] == chain
                and payload["tensor_id"] == item.logical_id(revision),
                "Report belongs to another checkpoint",
            )
            require(
                type(runtime) is dict
                and runtime.get("type")
                in {"dense", "onnx", "onnx-web", "openvino", "tflite", "transformers"},
                "Use a built-in checkpoint runtime with no external files",
            )
            engine = runner_from_config(
                runtime, trusted=studio.trusted, assets=studio.inputs
            )
            require(
                engine.identity == payload["runtime"],
                "Report runtime settings do not match",
            )
            _write_result(path, evidence, runtime)
            record.append(
                dict(name=label, id=evidence["id"], eligible=score["eligible"])
            )
        entry = (Path("model") / project.model.entry).as_posix()
        json_new(
            tmp / "project.json",
            dict(
                type="workshop.studio.v1",
                embedded=True,
                model=entry,
                kind="archive" if structural else "tensor",
            ),
        )
        project.verify_base()
    return dict(project=name, revision=revision, base=project.base_id, reports=record)


def pack(
    project,
    revision,
    archive,
    *,
    name="Imported branch",
    reports=None,
    max_bytes=None,
    scratch=None,
):
    """Export a single CLI experiment as a private, resumable Studio workspace."""
    from .studio import Studio

    target = Path(archive).absolute()
    _separate(project, target)
    _separate(
        project, Path(scratch) if scratch is not None else Path(tempfile.gettempdir())
    )
    _outside(project.root, target)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="workshop-pack-") as root:
        studio = Studio(
            Path(root) / "Workshop", trusted=bool(getattr(project, "trusted", False))
        )
        result = add_project(studio, project, revision, name=name, reports=reports)
        return dict(**save(studio.root, target, max_bytes=max_bytes), imported=result)


def _report_list(path):
    from .common import inside, load

    if not path:
        return {}
    path = Path(path)
    raw = load(path)
    require(type(raw) is dict and raw, "Supply a nonempty mapping of reports")
    result = {}
    for key, info in raw.items():
        keys(info, ["file", "runtime"])
        result[key] = (inside(path.parent, info["file"]), info["runtime"])
    return result


def commands(parser):
    """Register the same private snapshot commands for installed and source launchers."""
    sub = parser.add_subparsers(dest="workspace_op", required=True)
    for name, text in (
        ("save", "write a verified private workspace ZIP"),
        (
            "pack",
            "copy a CLI branch and selected reports into a new private workspace ZIP",
        ),
        ("check", "verify a private ZIP without extracting"),
        ("open", "restore to a fresh folder"),
    ):
        cmd = sub.add_parser(name, help=text, description=text, allow_abbrev=False)
        if name == "save":
            cmd.add_argument("workspace", type=Path)
        if name == "pack":
            cmd.add_argument("model", type=Path)
            cmd.add_argument("history", type=Path)
            cmd.add_argument("revision", help="full branch ID")
            cmd.add_argument(
                "--name", default="Imported branch", help="new Studio project name"
            )
            cmd.add_argument(
                "--reports",
                type=Path,
                help="JSON mapping names to a local file and runtime settings",
            )
            cmd.add_argument(
                "--scratch",
                type=Path,
                help="temporary folder outside the model and history",
            )
            cmd.add_argument(
                "--trusted", action="store_true", help="permit trusted model containers"
            )
        cmd.add_argument("archive", type=Path, help="private Workshop workspace ZIP")
        if name == "open":
            cmd.add_argument("workspace", type=Path, help="new workspace folder")
        if name not in ("save", "pack"):
            cmd.add_argument(
                "--sha256", help="expected archive SHA-256 from a trusted source"
            )
        cmd.add_argument(
            "--max-bytes", type=int, help="optional cap on total unpacked bytes"
        )


def execute(args):
    opts = dict(max_bytes=args.max_bytes)
    if args.workspace_op == "pack":
        from .archive import ArchiveProject
        from .history import Project

        if (args.history / "archive.json").is_file():
            project = ArchiveProject(args.model, args.history, create=False)
        else:
            project = Project(
                args.model, args.history, create=False, trusted=args.trusted
            )
        return pack(
            project,
            args.revision,
            args.archive,
            name=args.name,
            reports=_report_list(args.reports),
            scratch=args.scratch,
            **opts,
        )
    if args.workspace_op == "save":
        return save(args.workspace, args.archive, **opts)
    opts["sha256"] = args.sha256
    if args.workspace_op == "open":
        return restore(args.archive, args.workspace, **opts)
    return verify(args.archive, **opts)
