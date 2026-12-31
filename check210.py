"""Check every packaged file and symlink. Ignores personal Workspace outputs."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import sys
import stat
import platform


def check(root):
    manifest = root / "Portable-files.json"
    if manifest.resolve() != manifest or not manifest.is_file():
        raise ValueError("Portable-files.json is missing or redirected")
    data = json.loads(manifest.read_bytes())
    if data.get("edition") != 210 or data.get("platform") not in ("Windows", "Linux"):
        raise ValueError("Unknown inventory")
    arch = data.get("arch", "x64")
    if arch not in ("arm64","x64") or (arch=="arm64" and data["platform"]!="Linux"):
        raise ValueError("Unsupported processor in inventory")
    hardware=platform.machine().lower()
    if arch=="arm64" and hardware not in ("arm64","aarch64"):
        print("This release needs an ARM64 runtime")
    if arch=="x64" and hardware not in ("amd64","x86_64","x64"):
        print("This release needs an x86-64 runtime")
    required={"check210.py","Verify Workshop.cmd","workshop.cmd","Open Workshop.cmd",
              "NeuronWorkshop/workshop.py","NeuronWorkshop/SHA256SUMS","NeuronWorkshop/experiments.py",
              "Runtime/python.exe","Research/edit_planner.py","NeuronWorkshop/wsp_tools/wsp_live_surgery.py"}
    missing=required.difference(data["files"])
    if missing:
        raise ValueError("Incomplete inventory. Missing "+", ".join(sorted(missing)))
    print("Verifying",len(data["files"]),"files. The first scan may take several minutes.",flush=True)
    seen = set()
    failures = []
    parents = {root}

    def directory(path):
        if path in parents:
            return True
        if not path.is_relative_to(root) or not directory(path.parent):
            return False
        attrs = path.lstat()
        valid = stat.S_ISDIR(attrs.st_mode) and not getattr(attrs, "st_file_attributes",0) & 0x400
        if valid:
            parents.add(path)
        return valid

    for rel, row in data["files"].items():
        key = PurePosixPath(rel)
        if (key.is_absolute() or str(key) != rel or ".." in key.parts or ":" in rel or
                "\\" in rel or not rel or key.parts[0] == "Workspace" or rel.casefold() in seen):
            raise ValueError("Invalid inventory path")
        seen.add(rel.casefold())
        p = root / key
        try:
            attrs = p.lstat() if directory(p.parent) else None
        except FileNotFoundError:
            attrs = None
        if attrs is None:
            failures.append(rel)
        elif row[0] == "link":
            if not p.is_symlink() or os.readlink(p) != row[1] or not p.resolve().is_relative_to(root) or not p.exists():
                failures.append(rel)
        elif not stat.S_ISREG(attrs.st_mode) or getattr(attrs,"st_file_attributes",0) & 0x400 or attrs.st_size != row[0]:
            failures.append(rel)
        else:
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != row[1]:
                    failures.append(rel)
        if len(seen) % 2000 == 0:
            print("Checked", len(seen), "of", len(data["files"]), flush=True)
    if len(seen)!=len(data["files"]):raise ValueError("Incomplete inventory")
    if failures:
        raise ValueError(str(len(failures)) + " changed or missing files\n" + "\n".join(failures[:12]))
    print("Verified", len(seen), "packaged files for", data["platform"], arch, "CPU")
    print("Compare the original archive hash with the release before trusting this copy.")
    print("Personal files in Workspace and additional files are outside this inventory.")


if __name__ == "__main__":
    try:
        check(Path(__file__).resolve().parent)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        sys.exit(str(error))
