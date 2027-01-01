"""Build a local results viewer and archive. Exclude all raw music recordings and checkpoint files."""

from base194 import *
from PIL import Image
import numpy as np
from io import BytesIO
from base64 import b64encode
from zipfile import ZipFile, ZIP_DEFLATED

OUT = LAB.parent.parent / "outputs/DoryStudio-194"


def screen():
    original = read(PRE / "prospect/result.json")
    labels = read("approved/heldout.json")
    slots = read("approved/live.json")["results"]
    panels = [
        np.load(PRE / "prospect/replica.npz")["image"],
        np.load("reserved.npz")["image"],
    ]
    cases = {}
    for k, ids, n in [
        ("fixed", original["losses"], 0),
        ("kept", original["wins"], 0),
        ("fail", labels["results"]["repaired"]["losses"], 1),
        ("gain", labels["results"]["repaired"]["wins"], 1),
    ]:
        cases[k] = []
        for i in ids:
            before = (
                original["measured"]["three"][i]
                if not n
                else labels["results"]["three"]["pred"][i]
            )
            after = slots["blind" if n else "known"]["pred"][i]
            truth = labels["truth"][i] if n else original["truth"][i]
            f = BytesIO()
            Image.fromarray(panels[n][i]).save(f, format="PNG")
            cases[k].append(
                dict(
                    index=int(i),
                    label=LABELS[truth],
                    before=LABELS[before],
                    after=LABELS[after],
                    image="data:image/png;base64," + b64encode(f.getvalue()).decode(),
                )
            )
    need(
        all(
            a["label"] == a["after"]
            for k in ["kept", "fixed", "gain"]
            for a in cases[k]
        ),
        "changed decisions",
    )
    rec = read("recordings/summary.json")
    data = dict(
        cases=cases,
        names=read("recordings/protocol.json")["classes"],
        raw=rec["raw"]["by_style"],
        cal=rec["adjusted"]["by_style"],
        tags=read("external.json"),
        metrics=read("scalar/summary.json")["stats"],
    )
    return (
        (LAB / "studio.html")
        .read_text("utf8")
        .replace(
            "/*DATA*/", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


def produce():
    OUT.mkdir()
    for a, b in [
        ("quality/Orbit-194.mp4", "Orbit-194.mp4"),
        ("finalmotion/movie.mp4", "Tidal-07.mp4"),
        ("responsive/movie.mp4", "Tidal-base.mp4"),
        ("show/orbit.png", "Orbit.png"),
        ("finalmotion/frame-036.png", "Tidal.png"),
        ("responsive/frame-036.png", "Native.png"),
        ("show/words.png", "Words.png"),
        ("boards/board0.png", "Board.png"),
        ("show/music.wav", "Orbit.wav"),
        ("finalmotion/music.wav", "Tidal.wav"),
        ("Guide.md", "Guide.md"),
        ("final_tests.log", "evidence/tests.log"),
    ]:
        dst = OUT / b
        dst.parent.mkdir(parents=True, exist_ok=True)
        clone(LAB / a, dst)
    (OUT / "audio").mkdir()
    for p in Path("generated").glob("*.wav"):
        clone(p, OUT / "audio" / p.name)
    for sub in [
        "scalar",
        "pairs",
        "approved",
        "precision",
        "recordings",
        "generated",
        "show",
        "quality",
        "boards",
        "alphabet",
        "responsive",
        "finalmotion",
        "DoryStudio",
    ]:
        for p in Path(sub).glob("*.json"):
            if sub == "DoryStudio" and p.name != "experiment.json":
                continue
            dst = OUT / "evidence" / sub / p.name
            dst.parent.mkdir(exist_ok=True)
            clone(p, dst)
    for name in [
        "orbit",
        "words",
        "tidal",
        "tidal-adaptive",
        "reserved",
        "ring-test",
        "external",
    ]:
        clone(Path(name + ".json"), OUT / "evidence" / (name + ".json"))
    (OUT / "Studio.html").write_text(screen(), "utf8")
    need(
        sha(OUT / "Tidal-07.mp4") == read("ring-test.json")["finalmotion"]["source"],
        "film changed",
    )
    need(
        read("show/receipt.json")["model"]
        == read("DoryStudio/experiment.json")["model"]
        == read("finalmotion/receipt.json")["model"],
        "mismatched weights",
    )
    files = [p for p in OUT.rglob("*") if p.is_file()]
    zfile = OUT / "WSP-194.zip"
    with ZipFile(zfile, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for p in files:
            z.write(p, p.relative_to(OUT).as_posix())
        for p in [*LAB.glob("*.py"), LAB / "ocr194.ps1", LAB / "studio.html"]:
            z.write(p, "source/" + p.name)
    with ZipFile(zfile) as z:
        need(z.testzip() is None, "bad archive")
    write(
        OUT / "SHA256.json",
        {k.relative_to(OUT).as_posix(): sha(k) for k in [*files, zfile]},
    )
    log("verified files", len(files), zfile.stat().st_size)


if __name__ == "__main__":
    produce()
