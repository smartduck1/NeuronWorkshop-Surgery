"""Share byte-identical payloads across model snapshots and verify a fresh compact copy.

Small-file archives can use History.save(..., share=True). Use ArchiveProject
for streaming edits or sets of files such as sharded and external-data models.
"""
from __future__ import annotations
import io
from pathlib import Path
from workshop_core.common import as_int,require,is_link,hashfile,publish_dir
from workshop_core.archive import _blocks
from .history import History,sha,publish,write


def fragments(raw,*,suffix=".onnx",minimum=1024):
    """Yield a contiguous partition of the original bytes. Preserve all metadata verbatim."""
    require(type(raw)is bytes and raw,"Supply the original file bytes")
    suffix=suffix.lower()
    as_int(minimum,"minimum shared payload",1)
    if suffix==".safetensors":
        from workshop_lab.cross.safepool import fragments as tensors
        yield from tensors(raw)
        return
    if suffix!=".onnx":
        yield from _blocks(io.BytesIO(raw))
        return
    import onnx
    from workshop_core.onnx_io import _all_tensors
    model=onnx.load_model_from_string(raw)
    blobs=[]
    for t in _all_tensors(model):
        require(not t.external_data and t.data_location!=onnx.TensorProto.EXTERNAL,
                "Use ArchiveProject for ONNX external data files")
        if len(t.raw_data)>=minimum:blobs.append(t.raw_data)
    cursor=0
    # Common protobuf ordering makes this linear in bytes. Skipping a payload
    # that occurs in another order only reduces deduplication.
    misses=0
    for data in blobs:
        pos=raw.find(data,cursor)
        if pos<0:
            misses+=1
            if misses>8:break
            continue
        if pos>cursor:yield raw[cursor:pos]
        yield raw[pos:pos+len(data)]
        cursor=pos+len(data)
    if cursor<len(raw):yield raw[cursor:]


def store_model(h,raw,*,suffix=".onnx"):
    """Store a per-model recipe of content-addressed pieces and verify the reconstructed bytes."""
    key=sha(raw)
    path=h._file(key)
    recipe=path.with_suffix(".parts.json")
    if not path.exists()and not recipe.exists():
        parts=[(h.put(c),len(c))for c in fragments(raw,suffix=suffix)]
        if not path.exists():
            try:write(recipe,dict(version=1,sha256=key,size=len(raw),parts=parts))
            except FileExistsError:pass
    require(h.get(key)==raw,"Reconstruction mismatch")
    return key


def _files(root):
    root=Path(root).resolve(strict=True)
    require(root.is_dir(),"Choose an archive")
    for f in root.rglob("*"):
        require(not is_link(f),"Unexpected link inside a history")
        if f.is_file():yield f


def size(root):
    return sum(p.stat().st_size for p in _files(root))


def compact(source,dest):
    """Clone reachable nodes, suites and runs. Leave the source untouched and never overwrite."""
    source=Path(source).resolve(strict=True)
    dest=Path(dest).resolve()
    require(source!=dest and source not in dest.parents and not dest.exists(),"Choose a new sibling directory")
    def receipts():
        return {p.relative_to(source):hashfile(p)for p in _files(source)
            if p.relative_to(source).parts[0]in {"nodes","suites","runs"}and p.suffix==".json"}
    files=receipts()
    a=History(source)
    require(a.names(),"Source contains no checkpoints")
    a.doctor()
    original=size(source)
    raw_size=0
    with publish_dir(dest)as fresh:
        b=History(fresh)
        for label in a.names():
            raw=a.model(label)
            raw_size+=len(raw)
            store_model(b,raw,suffix=a.node(label)["suffix"])
        for suite in a.names("suites"):
            b.put(a.get(a._read("suites",suite)["cases"]))
            for tag in a.names("runs/"+suite):
                b.put(a.get(a._read("runs/"+suite,tag)["answers"]))
        for f,key in files.items():
            raw=(source/f).read_bytes()
            require(sha(raw)==key,"Source changed while copying")
            publish(fresh/f,raw)
        b.doctor()
        for label in a.names():require(a.model(label)==b.model(label),"Model restore mismatch "+label)
        require(receipts()==files,"Source receipts changed")
        note=dict(nodes=len(a.names()),uncompressed_weights=raw_size,original_bytes=original,
                  shared_bytes=size(fresh),receipts=len(files),verified=True)
    return note


__all__=["fragments","store_model","size","compact"]
