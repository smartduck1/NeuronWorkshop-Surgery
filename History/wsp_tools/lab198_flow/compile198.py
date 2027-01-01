"""Write the final revision with a new header and checked, equal-sized tensor substitution."""

from base198 import *
from pack194 import (
    stream,
    header,
    struct,
    safe_open,
    load_file,
    save_file,
    torch,
    shutil,
)


def compile_live(out, patch):
    folder = FLOW / "DoryFlowVoice"
    meta = read(folder / "experiment.json")
    file = folder / "model.safetensors"
    need(sha(file) == meta["model"], "parent mismatch")
    out.mkdir()
    for k, h in meta["dependencies"].items():
        need(Path(k).name == k and sha(folder / k) == h, "dependency mismatch")
        clone(folder / k, out / k)
    for branch in [FLOW / "voicefilter", patch]:
        need(
            sha(branch / "weights.safetensors")
            == read(branch / "lock.json")["weights"],
            "surgery drift",
        )
    need(
        read(FLOW / "voicefilter/lock.json")["donor"]
        == meta["flow_branches"]["detector"],
        "detector drift",
    )
    change = load_file(patch / "weights.safetensors")
    extras = {
        "flow.voicefilter." + k: v
        for k, v in load_file(FLOW / "voicefilter/weights.safetensors").items()
    }
    extras.update(
        {
            "flow.chronology." + k: change[k]
            for k in ["link", "influence", "confidence", "palette"]
            if k in change
        }
    )
    blob = out / "plus.safetensors"
    save_file(extras, blob)
    first, info = header(file)
    more, keys = header(blob)
    offset = file.stat().st_size - first
    for k, d in keys.items():
        if k == "__metadata__":
            continue
        need(k not in info, "collision")
        d["data_offsets"] = [v + offset for v in d["data_offsets"]]
        info[k] = d
    begin, end = info["flow.chronology.change"]["data_offsets"]
    payload = change["change"].contiguous().numpy().tobytes()
    need(len(payload) == end - begin, "unexpected weight length")
    branch = sha(patch / "weights.safetensors")
    gate = sha(FLOW / "voicefilter/weights.safetensors")
    info["__metadata__"].update(parent_voice=meta["model"], binding=branch, filter=gate)
    head = json.dumps(info, separators=(",", ":")).encode()
    head += b" " * ((-len(head) - 8) % 256)
    target = out / "model.safetensors"
    with target.open("xb") as dst:
        dst.write(struct.pack("<Q", len(head)))
        dst.write(head)
        with file.open("rb") as src:
            src.seek(first)
            stream(src, dst, begin)
            dst.write(payload)
            src.seek(first + end)
            shutil.copyfileobj(src, dst, 8 << 20)
        with blob.open("rb") as src:
            src.seek(more)
            shutil.copyfileobj(src, dst, 8 << 20)
    with safe_open(target, framework="pt") as f:
        count = len(f.keys())
        need(count == meta["tensors"] + len(extras), "wrong tensor count")
        for key, x in (
            extras | {"flow.chronology." + k: v for k, v in change.items()}
        ).items():
            need(
                torch.equal(x, f.get_tensor(key)) and torch.isfinite(x).all(),
                "bad substitution",
            )
    blob.unlink()
    meta["flow_branches"].update(chronology=branch, voicefilter=gate)
    meta.update(parent_voice=meta["model"], tensors=count, model=sha(target))
    write(out / "experiment.json", meta)
    log("compiled", count, meta["model"])


if __name__ == "__main__":
    compile_live(Path(sys.argv[1]), Path(sys.argv[2]))
