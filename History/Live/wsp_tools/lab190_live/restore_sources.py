"""Preview or restore only the pre-existing integrated source files. Leaves the labs and evidence in place."""

from pathlib import Path
import argparse, hashlib, json, os, tempfile


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def need(test, reason):
    if not test:
        raise ValueError(reason)


def restore(lab, apply):
    root = lab.resolve().parent
    need(root.name == "wsp_tools", "wrong tool folder")
    status = json.loads((lab / "installed.json").read_bytes())
    backup = Path(status["backup"]).resolve()
    previous = {
        r["name"]: r["sha"].lower()
        for r in json.loads((backup / "manifest.json").read_bytes())
    }
    pending = []
    for filename, key in status["prior"].items():
        if key is None:
            continue
        need(
            Path(filename).name == filename and filename.endswith(".py"),
            "unexpected filename",
        )
        dst = (root / filename).resolve()
        src = (backup / filename).resolve()
        need(dst.parent == root and src.parent == backup, "unsafe path")
        check = sha(dst)
        need(previous.get(filename) == key == sha(src), "bad backup " + filename)
        if check == key:
            continue
        need(check == status["hashes"][filename], "new edits in " + filename)
        pending.append((dst, src, key, check))
    print("Original files eligible for restore", len(pending))
    for dst, src, key, check in pending:
        print(dst.name)
        if not apply:
            continue
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(src.read_bytes())
            tmp.flush()
            os.fsync(tmp.fileno())
            path = Path(tmp.name)
        try:
            need(sha(path) == key and sha(dst) == check, "changed source")
            os.replace(path, dst)
            need(sha(dst) == key, "restore failed")
        finally:
            path.unlink(missing_ok=True)
    return len(pending)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    restore(Path(__file__).parent, ap.parse_args().apply)
