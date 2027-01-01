"""Stream the parent and new parameters into one independent checkpoint. Never write through the parent."""

from vision193 import *
import struct, shutil


def header(p):
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        need(n < 100_000_000, "bad header")
        return n + 8, json.loads(f.read(n))


def compile(folder):
    folder.mkdir()
    exp = read(VOICE / "experiment.json")
    src = VOICE / "model.safetensors"
    need(sha(src) == exp["model"], "bad parent")
    for k, digest in exp["dependencies"].items():
        need(Path(k).name == k and sha(VOICE / k) == digest, "bad dependency")
        clone(VOICE / k, folder / k)
    deep = read(ROOT / "deep/freeze.json")
    gen = read(ROOT / "paint/evidence.json")
    routes = ROOT / "deep/native.safetensors"
    paint = ROOT / "paint/paint.safetensors"
    tower = VIS / "clip_vision/clip-vit-large-patch14.safetensors"
    with safe_open(ROOT / "features.safetensors", framework="pt") as f:
        donor = f.metadata()["donor"]
    need(
        sha(tower) == donor
        and sha(routes) == deep["hash"]
        and sha(paint) == gen["weights"]
        and deep["host"] == gen["meta"]["parent"] == exp["model"],
        "inconsistent donors",
    )
    extra = {"vision." + k: v for k, v in weights(tower, "cpu").items()}
    extra.update({"route." + k: v for k, v in load_file(routes).items()})
    extra.update(
        {
            "paint." + k: v
            for k, v in load_file(paint).items()
            if not k.startswith("text_")
        }
    )
    part = folder / "sight.part"
    save_file(extra, part)
    offset, a = header(src)
    shift = src.stat().st_size - offset
    skip, b = header(part)
    a["__metadata__"].update(
        {
            "version": "193",
            "voice": exp["model"],
            "vision": donor,
            "route": deep["hash"],
            "paint": gen["weights"],
            "program": deep["final"]["program"],
        }
    )
    for key, spec in b.items():
        need(key not in a, "key collision")
        spec["data_offsets"] = [shift + i for i in spec["data_offsets"]]
        a[key] = spec
    buf = json.dumps(a, ensure_ascii=False, separators=(",", ":")).encode()
    buf += b" " * ((-8 - len(buf)) % 256)
    dst = folder / "model.safetensors"
    with dst.open("xb") as out:
        out.write(struct.pack("<Q", len(buf)))
        out.write(buf)
        for p, n in [(src, offset), (part, skip)]:
            with p.open("rb") as f:
                f.seek(n)
                shutil.copyfileobj(f, out, 16 << 20)
    with safe_open(dst, framework="pt") as f:
        need(
            len(f.keys()) == exp["host_keys"] + exp["speech_keys"] + len(b), "bad count"
        )
        for key, v in extra.items():
            need(torch.equal(v, f.get_tensor(key)), key)
    part.unlink()
    exp.update(
        format="sight193",
        voice=exp["model"],
        model=sha(dst),
        donor=donor,
        sight_keys=len(b),
        program=deep["final"]["program"],
        status="research",
    )
    write(folder / "experiment.json", exp)
    log("single checkpoint", exp["model"], dst.stat().st_size, "new tensors", len(b))


if __name__ == "__main__":
    compile(Path(sys.argv[1]))
