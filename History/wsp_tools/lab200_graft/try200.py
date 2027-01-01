"""Pass raw photo files and a WAV to the baked model. Or replay the held panel to verify serialization."""

from stimulus200 import *
import argparse


def input_image(p):
    from PIL import Image, ImageOps

    with Image.open(p) as im:
        a = np.asarray(
            ImageOps.fit(
                ImageOps.exif_transpose(im).convert("RGB"),
                (224, 224),
                method=Image.Resampling.BICUBIC,
            )
        )
        return torch.from_numpy(a.copy())


def run(a):
    folder = Path(a.folder)
    exp = read(folder / "experiment.json")
    need(exp["format"] == "graft200", "expected a baked model")
    m, tok = load_host(folder)
    if a.replay:
        d = dataset()
        prefix = sensors(folder)
        x = reencode(prefix, d, "test", 600)
        del prefix
        y = respond(m, x, 150)
        ref = read(Path(a.replay) / (a.arm + ".json"))["tokens"]
        check = dict(
            sha=exp["model"],
            same=sum(z == w for z, w in zip(ref, y.tolist(), strict=True)),
            n=len(y),
            score=score(y, word_ids(tok), d, "test"),
        )
        log("baked replay", check)
        write(Path(a.save), check)
        need(check["same"] == len(y), "baked decisions changed")
    else:
        prefix = sensors(folder)
        images = torch.stack([input_image(p) for p in [a.left, a.right]])[None]
        samples = torch.from_numpy(window(mono(str(a.wav))))[None]
        x = observe_pair(prefix, images, samples)
        out = respond(m, x)
        print(
            json.dumps(
                dict(
                    id=int(out[0]),
                    raw_word=tok.decode(out.tolist(), skip_special_tokens=False),
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    for name in ("left", "right", "wav"):
        p.add_argument(name, nargs="?")
    p.add_argument("--replay")
    p.add_argument("--arm", default="woven")
    p.add_argument("--save")
    a = p.parse_args()
    if not ((a.replay and a.save) or (a.left and a.right and a.wav)):
        p.error("use LEFT RIGHT WAV, or --replay TRIAL --save NEWFILE")
    run(a)
