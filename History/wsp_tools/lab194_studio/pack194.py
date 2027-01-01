"""Single-file compilation for research use. Copy each inherited tensor and replace only the approved map."""

from base194 import *
from pack193 import header
from safetensors.torch import load_file, save_file
from safetensors import safe_open
import struct, torch, shutil


def stream(src, dst, n):
    while n:
        buf = src.read(min(n, 8 << 20))
        need(buf, "short file")
        dst.write(buf)
        n -= len(buf)


def pack(folder):
    folder.mkdir()
    old = read(MODEL / "experiment.json")
    src = MODEL / "model.safetensors"
    s = LAB / "score.safetensors"
    chosen = read(LAB / "approved/freeze.json")
    live = read(LAB / "approved/live.json")
    need(sha(src) == old["model"] == chosen["host"] == live["model"], "parent mismatch")
    need(
        sha(LAB / "approved/deltas.safetensors") == chosen["changes"], "patch mismatch"
    )
    need(
        sha(LAB / "alphabet/glyph.safetensors")
        == read(LAB / "alphabet/fit.json")["weights"],
        "glyph mismatch",
    )
    need(sha(s) == read(LAB / "generated/protocol.json")["weights"], "music mismatch")
    need(
        sha(LAB / "recordings/readout.safetensors")
        == read(LAB / "recordings/lock.json")["hash"],
        "audio calibration mismatch",
    )
    for k, h in old["dependencies"].items():
        need(Path(k).name == k and sha(MODEL / k) == h, "configuration mismatch")
        clone(MODEL / k, folder / k)
    for srcf, dst in [
        ("musicgen/config.json", "sound-config.json"),
        ("musicgen/README.md", "MusicGen-README.md"),
    ]:
        clone(LAB / srcf, folder / dst)
        old["dependencies"][dst] = sha(folder / dst)
    data = {
        "glyph." + k: v
        for k, v in load_file(LAB / "alphabet/glyph.safetensors").items()
    }
    data.update(
        {
            "hearing." + k: v
            for k, v in load_file(LAB / "recordings/readout.safetensors").items()
        }
    )
    key = "route.h55.A"
    delta = load_file(LAB / "approved/deltas.safetensors")[
        "step" + str(chosen["chosen"])
    ]
    with safe_open(src, framework="pt") as f:
        before = f.get_tensor(key)
        changed = before + delta
        payload = changed.numpy().tobytes()
    aux = folder / "learned.part"
    save_file(data, aux)
    n, meta = header(src)
    offset = src.stat().st_size - n
    first, last = meta[key]["data_offsets"]
    need(len(payload) == last - first and torch.isfinite(changed).all(), "bad edit")
    parts = []
    for file, prefix in [(aux, ""), (s, "score.")]:
        start, keys = header(file)
        for name, desc in keys.items():
            if name == "__metadata__":
                continue
            need(prefix + name not in meta, "duplicate key")
            desc["data_offsets"] = [v + offset for v in desc["data_offsets"]]
            meta[prefix + name] = desc
        parts.append((file, start))
        offset += file.stat().st_size - start
    prog = ",".join(live["program"])
    meta["__metadata__"].update(
        version="194",
        sight=old["model"],
        program=prog,
        score=sha(s),
        license_music="CC-BY-NC-4.0",
        edit=chosen["changes"],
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
        for file, start in parts:
            with file.open("rb") as f:
                f.seek(start)
                shutil.copyfileobj(f, out, 8 << 20)
    with safe_open(dest, framework="pt") as f:
        need(torch.equal(f.get_tensor(key), changed), "weight verification failed")
        total = len(f.keys())
        for k, v in data.items():
            need(torch.equal(v, f.get_tensor(k)), "feature mismatch")
    aux.unlink()
    old.update(
        sight=old["model"],
        format="studio194",
        model=sha(dest),
        tensors=total,
        program=prog,
        score=sha(s),
        status="local noncommercial research",
    )
    write(folder / "experiment.json", old)
    log("packed", old["model"], dest.stat().st_size, total)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
