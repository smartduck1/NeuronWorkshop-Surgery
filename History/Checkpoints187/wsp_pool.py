"""Share model tensors, suites and predictions across independent histories while keeping original names."""

import argparse
import json
from pathlib import Path

from wsp_history import History, canonical, publish, sha, token, write
from wsp_store import size, store_model


class Pooled(History):
    def __init__(self, folder, name):
        super().__init__(folder / "histories" / token(name))
        self.objects = History(folder)

    def _file(self, h):
        return self.objects._file(h)


def records(path):
    return {
        p.relative_to(path).as_posix(): sha(p.read_bytes())
        for k in ("nodes", "runs", "suites")
        for p in (path / k).rglob("*.json")
        if p.is_file()
    }


def transfer(source, dest):
    before = records(source.root)
    source.doctor()
    nodes = source.names()
    summary = {}
    for n in nodes:
        raw = source.model(n)
        r = source.node(n)
        if r["suffix"].lower() == ".onnx":
            store_model(dest, raw)
        else:
            dest.put(raw)
        summary[n] = dict(weight_sha=sha(raw), size=len(raw))
    for s in source.names("suites"):
        dest.put(source.get(source._read("suites", s)["cases"]))
        for n in source.names("runs/" + s):
            dest.put(source.get(source._read("runs/" + s, n)["answers"]))
    for k, h in before.items():
        data = (source.root / k).read_bytes()
        if sha(data) != h:
            raise ValueError("History changed during copy")
        publish(dest.root / k, data)
    if before != records(source.root):
        raise ValueError("History changed during copy")
    dest.doctor()
    if any(source.model(n) != dest.model(n) for n in nodes):
        raise ValueError("Restore mismatch")
    return dict(nodes=summary, metadata=sha(canonical(before)))


def verify(root):
    manifest = json.loads((root / "pooled.json").read_bytes())
    if sha(canonical(manifest["histories"])) != manifest["digest"]:
        raise ValueError("Damaged catalog")
    for name, row in manifest["histories"].items():
        h = Pooled(root, name)
        if sha(canonical(records(h.root))) != row["metadata"]:
            raise ValueError("Changed history " + name)
        h.doctor()
        for key, node in row["nodes"].items():
            x = h.model(key)
            if node != {"weight_sha": sha(x), "size": len(x)}:
                raise ValueError("Wrong checkpoint")
    return manifest


def build(paths, root):
    if not paths:
        raise ValueError("No input histories")
    root = root.resolve()
    if any(p.resolve() == root or p.resolve() in root.parents for p in paths.values()):
        raise ValueError("Use a separate output")
    if len(set(p.resolve() for p in paths.values())) != len(paths):
        raise ValueError("Duplicate source")
    if len(set(token(k) for k in paths)) != len(paths):
        raise ValueError("Duplicate history")
    root.mkdir(parents=True, exist_ok=False)
    rows = {}
    for name, p in sorted(paths.items()):
        rows[name] = transfer(History(p), Pooled(root, name))
        rows[name]["original"] = size(p)
        print(name, len(rows[name]["nodes"]), flush=True)
    write(root / "pooled.json", dict(histories=rows, digest=sha(canonical(rows))))
    verify(root)
    return dict(
        before=sum(r["original"] for r in rows.values()),
        after=size(root),
        weights=sum(v["size"] for r in rows.values() for v in r["nodes"].values()),
        entries=sum(len(r["nodes"]) for r in rows.values()),
        distinct=len({v["weight_sha"] for r in rows.values() for v in r["nodes"].values()}),
        histories=len(rows),
        verified=True,
    )


def export(root, name, dest):
    r = verify(root)["histories"][token(name)]
    if root.resolve() in dest.resolve().parents:
        raise ValueError("Choose an external folder")
    dest.mkdir(parents=True, exist_ok=False)
    check = transfer(Pooled(root, name), History(dest))
    if check != {k: r[k] for k in ("metadata", "nodes")}:
        raise ValueError("Export drift")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_subparsers(dest="op", required=True)
    for op in ("build", "check", "export"):
        g = group.add_parser(op)
        g.add_argument("folder", type=Path)
        if op == "build":
            g.add_argument("receipt", type=Path)
            g.add_argument("inputs", nargs="+")
        if op == "export":
            g.add_argument("name")
            g.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.op == "build":
        paths = {k: Path(v) for k, v in (item.split("=", 1) for item in a.inputs)}
        if len(paths) != len(a.inputs) or a.receipt.exists():
            raise ValueError("Use distinct names and a fresh receipt")
        result = build(paths, a.folder)
        write(a.receipt, result)
        print(result)
    elif a.op == "export":
        export(a.folder, a.name, a.dest)
    else:
        print("Verified", verify(a.folder)["digest"])
