"""Append a verified new set of tensors to a fresh parent copy. No changes to any parent tensor."""

from base196 import *
from pack194 import header, struct, safe_open, load_file, save_file, torch, shutil

BRANCHES = ["dynamics", "retinal", "materials", "hearing", "impact", "exchange"]


def pack(dest):
    old = read(MIND / "experiment.json")
    src = MIND / "model.safetensors"
    need(sha(src) == old["model"], "parent drift")
    root = whisper_source()
    donor = root / "model.safetensors"
    data = {"whisper." + k: v for k, v in load_file(donor).items()}
    filters = torch.tensor(read(root / "preprocessor_config.json")["mel_filters"])
    data["filters"] = (
        filters.reshape(80, 201).contiguous()
        if list(filters.shape) == [80, 201]
        else filters.T.contiguous()
    )
    need(data["filters"].shape == (80, 201), "bad bank")
    locks = {}
    for name in BRANCHES:
        folder = SITE / name
        file = folder / "weights.safetensors"
        lock = read(folder / "lock.json")
        need(sha(file) == lock["weights"], "changed branch")
        locks[name] = lock["weights"]
        for k, v in load_file(file).items():
            data[name + "." + k] = v
    need(
        read(SITE / "exchange/protocol.json")["hearing"] == locks["hearing"],
        "incorrect hearing version",
    )
    need(
        read(SITE / "retinal/protocol.json")["material"] == locks["materials"],
        "incorrect material version",
    )
    dest.mkdir()
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(MIND / k) == h, "dependency changed")
        clone(MIND / k, dest / k)
    for name in ["config.json", "tokenizer.json"]:
        file = "whisper-" + name
        clone(root / name, dest / file)
        old["dependencies"][file] = sha(dest / file)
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
        need("sense." + name not in meta, "collision")
        meta["sense." + name] = desc
    meta["__metadata__"].update(
        version="196", mind=parent, addition=addition, whisper=sha(donor)
    )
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
                torch.isfinite(v).all() and torch.equal(v, f.get_tensor("sense." + k)),
                "tensor mismatch",
            )
        total = len(f.keys())
        need(total == old["tensors"] + len(data), "bad count")
    weights.unlink()
    old.update(
        format="sense196",
        mind=parent,
        model=sha(payload),
        addition=addition,
        tensors=total,
        branches=locks,
        whisper=sha(donor),
        status="local noncommercial research",
    )
    write(dest / "experiment.json", old)
    log("verified", old["model"], payload.stat().st_size, total)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
