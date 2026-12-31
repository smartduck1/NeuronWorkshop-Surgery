"""Prepare an offline kit for a machine with a compatible standard CPython.

Choose an existing, trusted set of wheels or explicitly allow a network
download. Keep the kit as the relocatable copy. Installation creates a
separate host-bound virtual environment and never installs into global Python.
"""

from __future__ import annotations

import ast
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from contextlib import contextmanager
from email.parser import BytesParser
from pathlib import Path

from .common import (
    WorkshopError,
    hashfile,
    inside,
    is_link,
    json_new,
    keys,
    load,
    publish_dir,
    relative,
    require,
    write_new,
)


def host():
    """Return the Python ABI, CPU architecture and platform required by this kit."""
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64", "x64"):
        arch = "x86_64"
    if arch in ("arm64", "aarch64"):
        arch = "aarch64"
    return dict(
        implementation=sys.implementation.name,
        os=sys.platform,
        architecture=arch,
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
        abi=sys.implementation.cache_tag,
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    )


def _profiles(src, names):
    text = (src / "pyproject.toml").read_text(encoding="utf-8")
    extra = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    profiles = {
        "core": ast.literal_eval(
            re.search(r"^dependencies\s*=\s*(\[.*\])", text, re.M)[1]
        )
    }
    for key, value in re.findall(r"^([a-z0-9_-]+)\s*=\s*(\[.*\])", extra, re.M):
        profiles[key] = ast.literal_eval(value)
    require(set(names) <= profiles.keys(), "Choose from " + ", ".join(profiles))
    packages = sorted({name for k in ["core", *names] for name in profiles[k]})
    require(
        all(
            re.fullmatch(
                r"[\w.-]+(?:[=><!~]{1,2}[a-zA-Z0-9.*+-]+(?:,[=><!~]{1,2}[a-zA-Z0-9.*+-]+)*)?",
                s,
            )
            for s in packages
        ),
        "Use simple package requirements in the project profiles",
    )
    return packages


def _norm(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def _wheel(p):
    try:
        return _wheel_metadata(p)
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError) as exc:
        raise WorkshopError(f"Unreadable wheel {p.name}") from exc


def _wheel_metadata(p):
    require(
        p.is_file()
        and not is_link(p)
        and p.suffix == ".whl"
        and re.fullmatch(r"[A-Za-z0-9_.!+-]+\.whl", p.name),
        "Use regular wheel files",
    )
    with zipfile.ZipFile(p) as z:
        items = z.infolist()
        names = [
            r
            for r in items
            if r.filename.endswith(".dist-info/METADATA") and r.filename.count("/") == 1
        ]
        require(
            len(names) == 1 and names[0].file_size <= 16 << 20, "Unknown wheel metadata"
        )
        seen = set()
        for item in items:
            rel = relative(item.filename.rstrip("/"))
            require(
                rel == item.orig_filename.rstrip("/")
                and rel not in seen
                and not (item.flag_bits & 1)
                and ((item.external_attr >> 16) & 0o170000) != 0o120000,
                "Unexpected wheel path",
            )
            seen.add(rel)
        meta = BytesParser().parsebytes(z.read(names[0]), headersonly=True)
        name, version = meta.get("Name"), meta.get("Version")
    require(
        name
        and version
        and re.fullmatch("[a-zA-Z0-9_.-]+", name)
        and re.fullmatch(r"[a-zA-Z0-9.+!_-]+", version),
        "Invalid distribution metadata",
    )
    require(
        len(p.stem.split("-")) in (5, 6)
        and _norm(p.name.split("-", 1)[0]) == _norm(name)
        and p.stem.split("-")[1] == version,
        "Wheel filename differs from metadata",
    )
    return dict(
        file=p.name,
        name=_norm(name),
        version=version,
        size=p.stat().st_size,
        sha256=hashfile(p),
    )


def _python(directory):
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")


def _environment():
    settings = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("PIP_", "PYTHON", "VIRTUAL_ENV", "CONDA_"))
    }
    settings.update(
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INPUT="1",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    return settings


def _run(exe, *args, cwd=None, show=False):
    proc = subprocess.run(
        [str(exe), "-I", "-B", "-X", "utf8", *map(str, args)],
        cwd=cwd,
        env=_environment(),
        stdout=None if show else subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf8",
        errors="replace",
    )
    if proc.returncode:
        text = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise WorkshopError(
            "Environment setup failed. "
            + (" ".join(text[-5:])[:1200] or str(proc.returncode))
        )
    return (proc.stdout or "").strip()


def _venv(folder, *, pip):
    # A new CPython process prevents this tool from inheriting caller package paths.
    require(
        sys.implementation.name == "cpython",
        "Use a standard CPython with venv and ensurepip",
    )
    _run(
        sys.executable,
        "-m",
        "venv",
        "--copies",
        *([] if pip else ["--without-pip"]),
        folder,
    )
    exe = _python(folder)
    require(exe.is_file(), "Could not create the private interpreter")
    return exe


@contextmanager
def _pip():
    with tempfile.TemporaryDirectory(prefix="workshop-installer-") as temp:
        exe = _venv(Path(temp) / "Installer", pip=True)
        yield exe


def _audit_files(wheels):
    rows = []
    for p in sorted(wheels.iterdir()):
        rows.append(_wheel(p))
    require(
        rows and len({r["name"] for r in rows}) == len(rows),
        "Supply exactly one wheel per distribution",
    )
    require(
        any(r["name"] == "numpy" for r in rows),
        "Include NumPy and all dependencies in the wheel folder",
    )
    return rows


def _setup_files(root):
    files = {}
    for key in (
        "Setup Workshop.cmd",
        "setup-workshop.sh",
        "Setup Workshop.command",
        "READ ME FIRST.txt",
    ):
        files[key] = hashfile(inside(root, key))
    return files


_START_WIN = r"""@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if defined NEURON_WORKSHOP_PYTHON goto custom
where.exe py.exe >nul 2>&1
if errorlevel 1 goto python
py.exe -@MINOR@ -I -B -X utf8 ".\NeuronWorkshop\workshop.py" kit install . ".\Installed"
goto finish
:custom
"%NEURON_WORKSHOP_PYTHON%" -I -B -X utf8 ".\NeuronWorkshop\workshop.py" kit install . ".\Installed"
goto finish
:python
python.exe -I -B -X utf8 ".\NeuronWorkshop\workshop.py" kit install . ".\Installed"
:finish
set "CODE=%errorlevel%"
popd
if "%CODE%"=="0" echo Open Installed and double-click Open Workshop.cmd.
pause
exit /b %CODE%
"""
_START_SH = """#!/bin/sh
set -eu
base=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
python="${NEURON_WORKSHOP_PYTHON:-}"
if [ -z "$python" ]; then
    if command -v python@MINOR@ >/dev/null 2>&1; then python=python@MINOR@; else python=python3; fi
fi
exec "$python" -I -B -X utf8 "$base/NeuronWorkshop/workshop.py" kit install "$base" "$base/Installed"
"""


def prepare(output, *, wheels=None, download=False, profiles=()):
    """Freeze a source copy and a platform-specific set of wheels. No private workspace is read."""
    import workshop

    require(
        type(download) is bool and download == (wheels is None),
        "Choose either a complete, trusted local wheel folder or explicit --download",
    )
    require(
        type(profiles) in (tuple, list) and all(type(x) is str for x in profiles),
        "Pass a list of profiles",
    )
    meta = host()
    if wheels is not None:
        folder = Path(wheels).absolute()
        require(
            folder.is_dir() and not is_link(folder),
            "Choose a dedicated folder of trusted wheels",
        )
        require(
            not Path(output).resolve().is_relative_to(folder.resolve()),
            "Keep the output beside the wheel folder",
        )
    with publish_dir(output) as tmp:
        src = tmp / "NeuronWorkshop"
        workshop.unpack(src)
        required = _profiles(src, profiles)
        dest = tmp / "Wheels"
        dest.mkdir()
        if download:
            with _pip() as installer:
                _run(
                    installer,
                    "-m",
                    "pip",
                    "--isolated",
                    "--disable-pip-version-check",
                    "download",
                    "--dest",
                    dest,
                    "--only-binary",
                    ":all:",
                    "--index-url",
                    "https://pypi.org/simple",
                    "--no-cache-dir",
                    *required,
                )
        else:
            for record in _audit_files(folder):
                shutil.copyfile(inside(folder, record["file"]), dest / record["file"])
        rows = _audit_files(dest)
        require(
            {_norm(re.split("[<>=!~]", n, 1)[0]) for n in required}
            <= {r["name"] for r in rows},
            "The supplied wheels do not cover the selected profiles",
        )
        win_setup = _START_WIN.replace("@MINOR@", meta["python"])
        write_new(tmp / "Setup Workshop.cmd", win_setup.replace("\n", "\r\n"))
        for name in ("setup-workshop.sh", "Setup Workshop.command"):
            write_new(tmp / name, _START_SH.replace("@MINOR@", meta["python"]))
            (tmp / name).chmod(0o755)
        write_new(
            tmp / "READ ME FIRST.txt",
            f"""Offline setup for Neuron Workshop 208
Prepared for {meta["os"]} {meta["architecture"]} and CPython {meta["python"]}

Use a compatible standard Python with venv and ensurepip installed.
Verify the kit against the provider's checksum and trust its packages first.
The wheels are executable software. No personal project is in this kit.

On Windows, double-click Setup Workshop.cmd.
On macOS or Linux, use sh ./setup-workshop.sh from this directory.
The launchers prefer Python {meta["python"]}. To choose it yourself, set
NEURON_WORKSHOP_PYTHON to its full executable path before setup.
Clear this variable afterwards to use Workshop's private interpreter.
Manual setup uses this command in the top folder

    python -I -B NeuronWorkshop/workshop.py kit install . Installed

Setup leaves a new folder named Installed. Open it and use Open Workshop.cmd
or sh ./open-workshop.sh. Keep Workspace with your data. For another computer
bring the original kit and run setup again there. The installed environment
uses that machine's Python and libraries. Do not move the installed copy.

A successful installation verifies package dependencies, imports NumPy
and runs the Workshop source check. Use workshop.cmd doctor --audit or
./workshop.sh doctor --audit to test installed optional backends.
""",
        )
        data = dict(
            type="workshop.kit.v1",
            host=meta,
            required=required,
            wheels=rows,
            source=hashfile(src / "SHA256SUMS"),
            setup=_setup_files(tmp),
        )
        json_new(tmp / "Kit.json", data)
        verify(tmp)
        result = dict(
            host=meta,
            requirements=required,
            packages=len(rows),
            sha256=hashfile(tmp / "Kit.json"),
            size=sum(r["size"] for r in rows),
        )
    return dict(result, kit=str(Path(output).absolute()))


def verify(folder, *, match=True):
    """Verify source, setup scripts, wheel names and hashes. The outer hash comes from the sender."""
    import workshop

    base = Path(folder).absolute()
    require(base.is_dir() and not is_link(base), "Use a real offline kit directory")
    base = base.resolve()
    info = keys(
        load(inside(base, "Kit.json"), limit=32 << 20),
        ["type", "host", "source", "required", "wheels", "setup"],
    )
    require(info["type"] == "workshop.kit.v1", "Invalid environment manifest")
    require(
        type(match) is bool and (not match or info["host"] == host()),
        "The kit targets a different OS, architecture or Python ABI",
    )
    require(_setup_files(base) == info["setup"], "Setup files changed")
    src = inside(base, "NeuronWorkshop", file=False)
    require(
        hashfile(inside(src, "SHA256SUMS")) == info["source"],
        "The kit source manifest changed",
    )
    workshop.verify_files(src, strict=True)
    files = inside(base, "Wheels", file=False)
    require(
        _audit_files(files) == info["wheels"],
        "The wheel set or one of its files changed",
    )
    return info


def _check_packages(exe, helper, required):
    # Use the temporary installer's vendored metadata library with the target interpreter.
    # Running pip check catches missing or incompatible transitive dependencies as well.
    home = _run(helper, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))")
    script = """import importlib.metadata as md,json,sys
sys.path.append(sys.argv[1])
from pip._vendor.packaging.requirements import Requirement
for name in json.loads(sys.argv[2]):
    req=Requirement(name)
    version=md.version(req.name)
    if not req.specifier.contains(version,prereleases=True):
        raise ValueError('Installed '+req.name+' '+version+' conflicts with '+name)
from pip._internal.cli.main import main
sys.exit(main(['--isolated','--disable-pip-version-check','check']))
"""
    import json

    _run(exe, "-c", script, home, json.dumps(required))


def install(folder, output):
    """Build one isolated native environment entirely from the kit. No network resolution."""
    import workshop

    root = Path(folder).resolve(strict=True)
    out = Path(output).absolute()
    require(
        not any(
            out.resolve().is_relative_to(root / x) for x in ("NeuronWorkshop", "Wheels")
        ),
        "Choose a separate output such as Installed",
    )
    info = verify(folder)
    with publish_dir(out) as tmp:
        app = tmp / "NeuronWorkshop"
        shutil.copytree(root / "NeuronWorkshop", app)
        require(
            hashfile(app / "SHA256SUMS") == info["source"],
            "Source changed during setup",
        )
        workshop.verify_files(app, strict=True)
        exe = _venv(tmp / "Runtime", pip=False)
        dest = Path(
            _run(exe, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))")
        )
        require(
            dest.resolve().is_relative_to((tmp / "Runtime").resolve()),
            "Interpreter selected an external install path",
        )
        with (
            _pip() as helper,
            tempfile.TemporaryDirectory(prefix="workshop-packages-") as t,
        ):
            lock = Path(t) / "requirements.txt"
            lock.write_text(
                "".join(
                    row["name"]
                    + "=="
                    + row["version"]
                    + " --hash=sha256:"
                    + row["sha256"]
                    + "\n"
                    for row in info["wheels"]
                ),
                encoding="ascii",
            )
            _run(
                helper,
                "-m",
                "pip",
                "--isolated",
                "--no-cache-dir",
                "--disable-pip-version-check",
                "install",
                "--no-index",
                "--no-deps",
                "--require-hashes",
                "--only-binary",
                ":all:",
                "--no-compile",
                "--no-warn-script-location",
                "--ignore-installed",
                "--target",
                dest,
                "--find-links",
                root / "Wheels",
                "--requirement",
                lock,
            )
            _check_packages(exe, helper, info["required"])
        for name in (
            "workshop.cmd",
            "Open Workshop.cmd",
            "open-workshop.sh",
            "workshop.sh",
        ):
            if name == "workshop.cmd":
                data = (
                    (app / name)
                    .read_bytes()
                    .replace(b"Runtime\\python.exe", b"Runtime\\Scripts\\python.exe")
                )
                write_new(tmp / name, data)
            else:
                shutil.copyfile(app / name, tmp / name)
                if name.endswith(".sh"):
                    (tmp / name).chmod(0o755)
        result = _run(exe, "-c", "import numpy; print(numpy.__version__)")
        _run(exe, app / "workshop.py", "verify", "--strict")
        require(verify(folder) == info, "Installation kit changed")
        json_new(
            tmp / "Installed.json",
            dict(kit=hashfile(root / "Kit.json"), host=host(), numpy=result),
        )
    return dict(
        installed=str(out),
        numpy=result,
        packages=len(info["wheels"]),
        network=False,
        launcher="Open Workshop.cmd" if os.name == "nt" else "open-workshop.sh",
    )


def commands(p):
    """Add three source-kit operations to a CLI parser."""
    sub = p.add_subparsers(dest="operation", required=True)
    q = sub.add_parser(
        "prepare", help="stage an offline kit for the same OS, CPU and Python version"
    )
    q.add_argument("output", type=Path)
    q.add_argument(
        "--profile",
        action="append",
        default=[],
        help="one optional pyproject extra. Repeat as needed",
    )
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--wheels",
        type=Path,
        help="a dedicated folder containing exactly one wheel per package",
    )
    g.add_argument(
        "--download",
        action="store_true",
        help="allow pip to fetch packages now from PyPI",
    )
    q = sub.add_parser("check", help="verify all source and package files in a kit")
    q.add_argument("folder", type=Path)
    q.add_argument(
        "--any-host",
        action="store_true",
        help="allow checking a kit built for another host",
    )
    q = sub.add_parser(
        "install",
        help="create a local environment using only the kit and standard Python",
    )
    q.add_argument("folder", type=Path)
    q.add_argument("output", type=Path)


def execute(args):
    if args.operation == "prepare":
        return prepare(
            args.output,
            wheels=args.wheels,
            download=args.download,
            profiles=args.profile,
        )
    if args.operation == "check":
        d = verify(args.folder, match=not args.any_host)
        return dict(
            host=d["host"], packages=len(d["wheels"]), source=d["source"], verified=True
        )
    return install(args.folder, args.output)
