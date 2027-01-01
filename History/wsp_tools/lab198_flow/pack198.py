"""Append a verified new set of tensors to a fresh parent copy. No changes to any parent tensor."""

from base198 import *
from pack194 import header, struct, safe_open, load_file, save_file, torch, shutil


def pack(dest):
    old = read(REVISED / "experiment.json")
    src = REVISED / "model.safetensors"
    need(sha(src) == old["model"], "parent drift")
    data = {}
    locks = {}
    for key, branch in [
        ("chronology", "signed"),
        ("detector", "detector"),
        ("number", "numbers"),
    ]:
        folder = FLOW / branch
        lock = read(folder / "lock.json")
        if key == "chronology":
            need(lock["parent"] == old["model"], "incorrect parent")
        file = folder / "weights.safetensors"
        need(sha(file) == lock["weights"], "weights drift")
        locks[key] = lock["weights"]
        for k, v in load_file(file).items():
            data[key + "." + k] = v
    dest.mkdir()
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(REVISED / k) == h, "dependency changed")
        clone(REVISED / k, dest / k)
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
        need("flow." + name not in meta, "collision")
        meta["flow." + name] = desc
    meta["__metadata__"].update(version="198", revised=parent, flow=addition)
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
                torch.isfinite(v).all() and torch.equal(v, f.get_tensor("flow." + k)),
                "tensor mismatch",
            )
        total = len(f.keys())
        need(total == old["tensors"] + len(data), "bad count")
    weights.unlink()
    old.update(
        format="flow198",
        revised=parent,
        model=sha(payload),
        flow=addition,
        tensors=total,
        flow_branches=locks,
        status="local research candidate",
    )
    write(dest / "experiment.json", old)
    log("verified", old["model"], payload.stat().st_size, total)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
