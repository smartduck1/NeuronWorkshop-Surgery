"""Append a verified new set of tensors to a fresh parent copy. No changes to any parent tensor."""

from base199 import *
from pack194 import header, struct, safe_open, load_file, save_file, torch, shutil


def pack(dest):
    old = read(SOURCE / "experiment.json")
    src = SOURCE / "model.safetensors"
    need(sha(src) == old["model"] == ARCHIVE, "wrong starting checkpoint")
    data = {}
    locks = {}
    for key in ["optic", "bridge", "lexical2", "field"]:
        folder = STUDY / key
        lock = read(folder / "lock.json")
        file = folder / "weights.safetensors"
        need(sha(file) == lock["weights"], "branch drift")
        locks[key] = lock["weights"]
        for k, v in load_file(file).items():
            data[key + "." + k] = v
    dest.mkdir()
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(SOURCE / k) == h, "dependency changed")
        clone(SOURCE / k, dest / k)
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
        need("prism." + name not in meta, "collision")
        meta["prism." + name] = desc
    meta["__metadata__"].update(version="199", flow_parent=parent, prism=addition)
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
                torch.isfinite(v).all() and torch.equal(v, f.get_tensor("prism." + k)),
                "tensor mismatch",
            )
        total = len(f.keys())
        need(total == old["tensors"] + len(data), "bad count")
    weights.unlink()
    old.update(
        format="prism199",
        flow_parent=parent,
        model=sha(payload),
        prism=addition,
        tensors=total,
        prism_branches=locks,
        status="local research candidate",
    )
    write(dest / "experiment.json", old)
    log("verified", old["model"], payload.stat().st_size, total)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
