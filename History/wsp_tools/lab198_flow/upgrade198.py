from base198 import *
from pack194 import header, struct, safe_open, load_file, save_file, torch, shutil


def upgrade(dst):
    src = DORY / "model.safetensors"
    old = read(DORY / "experiment.json")
    root = next(
        (
            Path.home()
            / ".cache/huggingface/hub/models--openai--whisper-large-v3/snapshots"
        ).glob("*/model.safetensors")
    ).parent
    need(sha(src) == old["model"], "parent changed")
    dst.mkdir()
    for name, h in old["dependencies"].items():
        need(Path(name).name == name and sha(DORY / name) == h, "dependency mismatch")
        clone(DORY / name, dst / name)
    for name in ["config.json", "tokenizer.json", "preprocessor_config.json"]:
        clone(root / name, dst / ("deep-" + name))
        old["dependencies"]["deep-" + name] = sha(dst / ("deep-" + name))
    donor = root / "model.safetensors"
    addition = sha(donor)
    offset, meta = header(src)
    prefix, keys = header(donor)
    base = src.stat().st_size - offset
    total = 0
    for name, entry in keys.items():
        if name == "__metadata__":
            continue
        need("deep." + name not in meta, "collision")
        entry["data_offsets"] = [base + p for p in entry["data_offsets"]]
        meta["deep." + name] = entry
        total += 1
    meta["__metadata__"].update(precursor=old["model"], ear=addition)
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * ((-len(head) - 8) % 256)
    file = dst / "model.safetensors"
    with file.open("xb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for p, skip in [(src, offset), (donor, prefix)]:
            with p.open("rb") as stream:
                stream.seek(skip)
                shutil.copyfileobj(stream, f, 8 << 20)
    with safe_open(file, framework="pt") as q, safe_open(donor, framework="pt") as r:
        need(len(q.keys()) == old["tensors"] + total, "count mismatch")
        for name in r.keys():
            t = r.get_tensor(name)
            need(
                torch.isfinite(t).all()
                and torch.equal(t, q.get_tensor("deep." + name)),
                "speech transplant mismatch",
            )
    old.update(
        precursor=old["model"],
        ear=addition,
        model=sha(file),
        tensors=old["tensors"] + total,
        deep_count=total,
    )
    write(dst / "experiment.json", old)
    log("upgraded", old["model"], file.stat().st_size)


if __name__ == "__main__":
    upgrade(Path(sys.argv[1]))
