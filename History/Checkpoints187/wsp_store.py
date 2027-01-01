"""Clone an append-only vault into a fresh location, sharing identical ONNX tensor payloads."""

import argparse
from pathlib import Path

import onnx

from wsp_history import History, publish, sha, write


def fragments(raw):
    model = onnx.load_model_from_string(raw)
    # Preserve every other byte, including the original protobuf ordering and unknown fields.
    chunks = []
    for t in model.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            raise ValueError("Use a self-contained ONNX export")
        data = t.raw_data
        if len(data) < 1024:
            continue
        start = raw.find(data)
        if start >= 0:
            chunks.append((start, start + len(data)))
    cursor = 0
    for a, b in sorted(chunks):
        if a < cursor:
            continue
        if cursor < a:
            yield raw[cursor:a]
        yield raw[a:b]
        cursor = b
    if cursor < len(raw):
        yield raw[cursor:]


def store_model(h, raw):
    key = sha(raw)
    path = h._file(key)
    recipe = path.with_suffix(".parts.json")
    if not path.exists() and not recipe.exists():
        parts = [(h.put(c), len(c)) for c in fragments(raw)]
        if not path.exists():
            doc = dict(version=1, sha256=key, size=len(raw), parts=parts)
            try:
                write(recipe, doc)
            except FileExistsError:
                pass
    if h.get(key) != raw:
        raise ValueError("Reconstruction mismatch")
    return key


def size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def compact(source, dest):
    source = source.resolve()
    dest = dest.resolve()
    if source == dest or source in dest.parents or dest.exists():
        raise FileExistsError("Choose a new sibling directory")
    a = History(source)
    a.doctor()
    files = {
        f.relative_to(source): sha(f.read_bytes())
        for f in source.rglob("*.json")
        if f.relative_to(source).parts[0] in ("nodes", "suites", "runs")
    }
    initial = size(source)
    b = History(dest)
    dest.mkdir(parents=True, exist_ok=False)
    naive = 0
    for label in a.names():
        model = a.model(label)
        naive += len(model)
        if a.node(label)["suffix"].lower() == ".onnx":
            store_model(b, model)
        else:
            b.put(model)
    for suite in a.names("suites"):
        b.put(a.get(a._read("suites", suite)["cases"]))
        for tag in a.names("runs/" + suite):
            b.put(a.get(a._read("runs/" + suite, tag)["answers"]))
    for f, key in files.items():
        raw = (source / f).read_bytes()
        if sha(raw) != key:
            raise ValueError("Source changed while copying")
        publish(dest / f, raw)
    if {
        f.relative_to(source)
        for f in source.rglob("*.json")
        if f.relative_to(source).parts[0] in ("nodes", "suites", "runs")
    } != files.keys():
        raise ValueError("New entry during copy")
    b.doctor()
    for label in a.names():
        if a.model(label) != b.model(label):
            raise ValueError("Restore mismatch " + label)
    return dict(
        nodes=len(a.names()),
        uncompressed_weights=naive,
        original_bytes=initial,
        shared_bytes=size(dest),
        receipts=len(files),
        verified=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    r = compact(a.source, a.dest)
    write(a.receipt, r)
    print(r)
