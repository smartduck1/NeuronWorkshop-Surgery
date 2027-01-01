"""Append a verified new set of tensors to a fresh parent copy. No changes to any parent tensor."""

from base197 import *
from pack194 import header, struct, safe_open, load_file, save_file, torch, shutil

BRANCHES = ["planning", "forecast", "soundfall", "temporal"]


def pack(dest, with_rgb=True, with_revision=True):
    old = read(SENSE / "experiment.json")
    src = SENSE / "model.safetensors"
    need(sha(src) == old["model"], "parent drift")
    data = {}
    locks = {}
    vision = (
        ["future", "transport"] + (["revision"] if with_revision else [])
        if with_rgb
        else []
    )
    for name in BRANCHES + vision:
        folder = WORLD / name
        need(read(folder / "protocol.json")["parent"] == old["model"], "wrong parent")
        file = folder / "weights.safetensors"
        lock = read(folder / "lock.json")
        need(sha(file) == lock["weights"], "changed branch")
        locks[name] = lock["weights"]
        for k, v in load_file(file).items():
            data[name + "." + k] = v
    need(
        read(WORLD / "temporal/protocol.json")["training"]
        == sha(WORLD / "soundfall/protocol.json"),
        "wrong timing source",
    )
    if with_rgb:
        for k in vision:
            need(
                all(
                    locks[name] == code
                    for name, code in read(WORLD / k / "protocol.json")[
                        "sources"
                    ].items()
                ),
                "changed conditioning path",
            )
    dest.mkdir()
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(SENSE / k) == h, "dependency changed")
        clone(SENSE / k, dest / k)
    write(dest / "forecast.json", read(WORLD / "forecast/lock.json"))
    old["dependencies"]["forecast.json"] = sha(dest / "forecast.json")
    weights = dest / "additions.safetensors"
    save_file(data, weights)
    parent = old["model"]
    addition = sha(weights)
    n, meta = header(src)
    offset = src.stat().st_size - n
    start, keys = header(weights)
    for name, desc in keys.items():
        if name == "__metadata__":
            continue
        desc["data_offsets"] = [v + offset for v in desc["data_offsets"]]
        need("world." + name not in meta, "collision")
        meta["world." + name] = desc
    meta["__metadata__"].update(version="197", sense=parent, world=addition)
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * ((-len(head) - 8) % 256)
    payload = dest / "model.safetensors"
    with payload.open("xb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for file, pos in [(src, n), (weights, start)]:
            with file.open("rb") as part:
                part.seek(pos)
                shutil.copyfileobj(part, f, 8 << 20)
    with safe_open(payload, framework="pt") as f:
        for k, v in data.items():
            need(
                torch.isfinite(v).all() and torch.equal(v, f.get_tensor("world." + k)),
                "tensor mismatch",
            )
        total = len(f.keys())
        need(total == old["tensors"] + len(data), "bad count")
    weights.unlink()
    old.update(
        format="world197",
        sense=parent,
        model=sha(payload),
        world=addition,
        tensors=total,
        world_branches=locks,
        status="local noncommercial research",
    )
    write(dest / "experiment.json", old)
    log("verified", old["model"], payload.stat().st_size, total)


if __name__ == "__main__":
    pack(Path(sys.argv[1]), "--basic" not in sys.argv, "--pair" not in sys.argv)
