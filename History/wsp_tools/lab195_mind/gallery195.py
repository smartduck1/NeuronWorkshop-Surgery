"""Build an offline evidence viewer. The images are byte-for-byte copies of the decoder outputs."""

from base195 import *
import shutil


def gallery(out):
    checks = WORK / "checks"
    out.mkdir(parents=True)
    assets = out / "frames"
    assets.mkdir()
    ev = out / "evidence"
    ev.mkdir()
    scene = checks / "imagine"
    details = read(scene / "details.json")
    lay = read(scene / "layout.json")
    a = read(checks / "measured/pixels.json")
    b = read(checks / "secondary/pixels.json")
    photos = read(checks / "crossings.json")["traces"]
    panels = {}
    for key in ["steady", "drift"]:
        data = lay[key + "_live"]
        panels[key] = [
            dict(
                dist=r,
                one=[a[key + step]["rows"][i]["perfect"] for step in "02"],
                two=[b[key + step]["rows"][i]["perfect"] for step in "02"],
            )
            for i, r in enumerate(data["dist"])
        ]
        for p in scene.glob(key + "*.png"):
            clone(p, assets / p.name)
    variants = []
    z = read(checks / "challenge_scores.json")["results"]
    for j, row in enumerate(read(checks / "challenge/before_pixels.json")):
        tag = row["condition"] + ("_y" if row["axis"] else "_x")
        info = z[tag]
        vals = [v.strip() for v in row["answers"][0]]
        # Show the first matched pair and the first error, if available.
        error = next(
            (
                i % 96
                for i, v in enumerate(vals)
                if info["expected"][i] and info["expected"][i] != v
            ),
            None,
        )
        for i in sorted({0, error} - {None}):
            frames = []
            for k in [i, i + 96]:
                name = f"probe_{j * 192 + k}.png"
                clone(checks / "challenge" / name, assets / name)
                frames.append(
                    dict(
                        name=name,
                        word=vals[k],
                        actual=info["expected"][k] or "tie",
                        difference=info["margins"][k],
                    )
                )
            variants.append(dict(tag=tag, index=i, frames=frames))
    for folder in [
        "imagine",
        "photos",
        "measured",
        "secondary",
        "challenge",
        "example",
    ]:
        d = ev / folder
        d.mkdir()
        for p in (checks / folder).glob("*.json"):
            clone(p, d / p.name)
    for p in checks.glob("*.json"):
        clone(p, ev / p.name)
    for fn in [
        "tests.log",
        "request.json",
        "run2/locked.json",
        "retain/lock.json",
        "DoryMind/experiment.json",
        "unseen.json",
    ]:
        clone(WORK / fn, ev / Path(fn).name)
    for fn in ["Research-goals.md", "GUIDE.md"]:
        clone(WORK / fn, out / fn)
    data = json.dumps(
        dict(details=details, panels=panels, variants=variants, photos=photos),
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    html = (
        Path(__file__)
        .with_name("gallery195.html")
        .read_text("utf8")
        .replace("DATA_HERE", data)
    )
    with (out / "Mind.html").open("x", encoding="utf8") as f:
        f.write(html)
    log(out, len(list(assets.iterdir())))


if __name__ == "__main__":
    gallery(Path(sys.argv[1]))
