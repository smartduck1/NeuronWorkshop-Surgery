from pathlib import Path
import hashlib, json, os, sys, shutil

HOME = Path.home()
HERE = Path(__file__).resolve().parent
LAB = Path(
    os.environ.get(
        "WSP192_HOME", str(HOME / "NeuronWorkshop/work/joint192")
    )
).resolve()
PRIOR = LAB.parent / "franken191"
TOOLS = (Path(__file__).resolve().parent.parent)
sys.path.append(str(TOOLS / "lab191_franken"))


def need(test, message):
    if not test:
        raise ValueError(message)


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, x):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(x, f, indent=1, ensure_ascii=False, allow_nan=False)


def clone(src, dst):
    with src.open("rb") as src_file, dst.open("xb") as dst_file:
        shutil.copyfileobj(src_file, dst_file, 8 * 1024**2)
    need(sha(src) == sha(dst), "bad snapshot")


def snapshot(folder):
    p = PRIOR / "copies"
    receipt = read(p / "sources.json")
    files = {
        "flow.onnx": HOME
        / "NeuronWorkshop/models/supertonic3_fp32/vector_estimator.onnx",
        "wave.onnx": p / "voice.onnx",
    }
    files.update(
        {
            n: p / "tts" / n
            for n in [
                "duration_predictor.int8.onnx",
                "text_encoder.int8.onnx",
                "voice.bin",
                "tts.json",
                "unicode_indexer.bin",
                "LICENSE",
            ]
        }
    )
    folder.mkdir(parents=True)
    digest = {}
    for name, src in files.items():
        if src.is_relative_to(p):
            need(
                sha(src) == receipt[src.relative_to(p).as_posix()]["sha256"],
                "donor changed",
            )
        clone(src, folder / name)
        digest[name] = sha(folder / name)
    write(folder / "donor.json", digest)
    print("verified copies", len(digest))


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]))
