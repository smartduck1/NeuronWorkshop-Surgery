"""Compile a new checkpoint. Keep every inherited tensor except one explicitly approved change."""

from base195 import *
from pack194 import header, stream, load_file, safe_open, struct, torch, shutil


def pack(folder, chosen):
    old = read(PARENT / "experiment.json")
    src = PARENT / "model.safetensors"
    lock = read(WORK / "retain/lock.json")
    ed = WORK / "retain/deltas.safetensors"
    frozen = read(chosen / "locked.json")
    net = chosen / "inner.safetensors"
    need(
        sha(src)
        == lock["host"]
        == old["model"]
        == read(chosen / "protocol.json")["model"],
        "parent drift",
    )
    need(
        sha(ed) == lock["delta"] and lock["trials"][lock["selected"]]["eligible"],
        "bad edit",
    )
    need(
        sha(net) == frozen["weights"]
        and frozen["protocol"] == sha(chosen / "protocol.json"),
        "bad lock",
    )
    folder.mkdir()
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(PARENT / k) == h, "bad dependency")
        clone(PARENT / k, folder / k)
    key = "route.h55.A"
    with safe_open(src, framework="pt") as f:
        before = f.get_tensor(key)
        delta = load_file(ed)["change" + str(lock["selected"])]
        changed = before + delta
        payload = changed.numpy().tobytes()
    n, meta = header(src)
    offset = src.stat().st_size - n
    first, last = meta[key]["data_offsets"]
    need(len(payload) == last - first and torch.isfinite(changed).all(), "invalid edit")
    start, keys = header(net)
    for name, desc in keys.items():
        if name == "__metadata__":
            continue
        desc["data_offsets"] = [v + offset for v in desc["data_offsets"]]
        need("mind." + name not in meta, "weight collision")
        meta["mind." + name] = desc
    meta["__metadata__"].update(
        version="195",
        studio=old["model"],
        imagination=frozen["weights"],
        repair=lock["delta"],
    )
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * ((-len(head) - 8) % 256)
    dest = folder / "model.safetensors"
    with dest.open("xb") as out:
        out.write(struct.pack("<Q", len(head)))
        out.write(head)
        with src.open("rb") as f:
            f.seek(n)
            stream(f, out, first)
            out.write(payload)
            f.seek(n + last)
            shutil.copyfileobj(f, out, 8 << 20)
        with net.open("rb") as f:
            f.seek(start)
            shutil.copyfileobj(f, out, 8 << 20)
    with safe_open(dest, framework="pt") as f:
        need(torch.equal(f.get_tensor(key), changed), "edit mismatch")
        for k, v in load_file(net).items():
            need(
                torch.isfinite(v).all() and torch.equal(f.get_tensor("mind." + k), v),
                "bad learned tensor",
            )
        total = len(f.keys())
    old.update(
        format="mind195",
        studio=old["model"],
        model=sha(dest),
        repair=lock["delta"],
        imagination=frozen["weights"],
        tensors=total,
        status="local noncommercial experiment",
    )
    write(folder / "experiment.json", old)
    log("verified", old["model"], total, dest.stat().st_size)


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
