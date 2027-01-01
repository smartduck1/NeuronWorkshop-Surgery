"""Render a structured scene, inspect an image, synthesize a style or listen to a local WAV."""

from studio194 import *
from music194 import soundfile
from paint193 import save_image, pixels
from PIL import Image, ImageOps
from scipy.io import wavfile
from scipy.signal import resample_poly
import argparse, math, shutil, subprocess


def listenfile(file):
    rate, a = wavfile.read(file)
    need(rate > 0 and a.ndim in [1, 2] and len(a) > rate, "use at least one second")
    if a.dtype == np.uint8:
        a = (a.astype(np.float32) - 128.0) / 128
    elif a.dtype.kind == "i":
        a = a.astype(np.float32) / float(-int(np.iinfo(a.dtype).min))
    else:
        a = a.astype(np.float32)
    if a.ndim == 2:
        a = a.mean(1)
    a = a[: rate * 8]
    g = math.gcd(32000, rate)
    x = resample_poly(a, 32000 // g, rate // g)
    return torch.tensor(x, device="cuda")[None].float()


def verdict(m, x):
    s, t = m.hear(x)
    return [
        dict(
            likelihood=STYLES[int(u.argmax())],
            calibrated=STYLES[int(v.argmax())],
            scores=u.tolist(),
            adjusted=v.tolist(),
        )
        for u, v in zip(s, t)
    ]


def beats(wave, frames, fps):
    # Route low-frequency energy back into requested latent scales. Soft onset and bounded envelope.
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import butter, sosfilt

    rate, y = wavfile.read(wave)
    need(rate == 32000 and y.ndim == 1, "expected 32 kHz mono")
    low = sosfilt(
        butter(3, [45, 210], fs=rate, btype="bandpass", output="sos"),
        y.astype(np.float32) / 32768.0,
    )
    a = np.sqrt([np.mean(v * v) for v in np.array_split(low, frames)])
    a = gaussian_filter1d(a, 1.0, mode="wrap")
    a = (a - np.median(a)) / max(float(np.ptp(a)), 1.0e-6)
    return np.clip(a, -0.6, 0.6)


def respond(scene, value):
    out = {**scene, "items": []}
    for item in scene["items"]:
        gain = item.get("bass", 0)
        need(0 <= gain <= 0.30, "bass gain must be 0 to 0.3")
        out["items"].append(dict(item, size=item["size"] * (1 + gain * value)))
    return out


def ffmpeg():
    path = os.environ.get("STUDIO_FFMPEG")
    if path:
        return path
    local = list(
        (TOOLS.parent / ".venv/Lib/site-packages/imageio_ffmpeg/binaries").glob(
            "ffmpeg*.exe"
        )
    )
    return str(local[0]) if local else shutil.which("ffmpeg")


@torch.no_grad()
def movie(c, scene, out, frames, fps):
    W, H = scene["canvas"]
    path = out / "movie.mp4"
    need(not path.exists() and W * H <= 1280 * 720, "video size")
    args = [
        ffmpeg(),
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(out / "music.wav"),
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-af",
        f"afade=t=in:d=0.04,afade=t=out:st={frames / fps - 0.45}:d=0.45",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(path),
    ]
    envelope = beats(out / "music.wav", frames, fps)
    stats = []
    start = tick()
    reference = None
    textrows = [i["at"][1] for i in scene["items"] if "text" in i]
    middle = int(np.mean(textrows)) if textrows else H // 2
    mask = slice(max(0, middle - 47), min(middle + 47, H))
    with subprocess.Popen(args, stdin=subprocess.PIPE) as job:
        try:
            for i in range(frames):
                frame = c.image(respond(scene, float(envelope[i])), i / frames)
                if i in {0, frames // 4, frames // 2, 3 * frames // 4, frames - 1}:
                    save_image(frame, out / f"frame-{i:03}.png")
                if i == 0:
                    reference = frame.clone()
                    previous = frame
                stats.append(
                    dict(
                        frame=i,
                        bass=float(envelope[i]),
                        central_band_error=float(
                            (frame[:, mask] - reference[:, mask]).abs().mean()
                        ),
                        frame_change=float((frame - previous).abs().mean()),
                    )
                )
                previous = frame
                job.stdin.write(pixels(frame).tobytes())
                if i % 36 == 0:
                    log("frame", i, round(tick() - start, 2))
        finally:
            job.stdin.close()
        need(job.wait() == 0, "video encoder failed")
    return dict(
        stats=stats,
        max_band=float(max(x["central_band_error"] for x in stats)),
        wrap_error=float(
            (c.image(respond(scene, float(envelope[0])), 1.0) - reference).abs().mean()
        ),
        seconds=tick() - start,
        video=sha(path),
    )


def demo(m, out):
    c = m.canvas()
    scene = read(LAB / "orbit.json")
    save_image(c.image(read(LAB / "words.json")), out / "words.png")
    save_image(c.image(scene), out / "orbit.png")
    need(sha(out / "orbit.png") == sha(LAB / "prototype-gpu.png"), "live scene differs")
    log("scene checked")
    styles = ["disco", "jazz", "classical"]
    y = m.album(styles, 6, 1194)
    for i, x in enumerate(y):
        soundfile(out / ("music.wav" if i == 0 else styles[i] + ".wav"), x)
    review = verdict(
        m,
        torch.cat(
            [listenfile(out / k) for k in ["music.wav", "jazz.wav", "classical.wav"]]
        ),
    )
    log("generated", [v["likelihood"] for v in review])
    audit = movie(c, scene, out, 144, 24)
    write(out / "motion.json", audit)
    log("movie", audit["max_band"], audit["wrap_error"])
    shuffled = [7, 1, 8, 2, 5, 9, 4, 0, 6, 3]
    independent = verdict(
        m,
        torch.cat(
            [listenfile(LAB / "generated" / (STYLES[k] + ".wav")) for k in shuffled]
        ),
    )
    log(
        "shuffle",
        sum(v["likelihood"] == STYLES[k] for k, v in zip(shuffled, independent)),
    )
    data = {}
    for name, file in [
        ("known", PRE / "prospect/replica.npz"),
        ("blind", LAB / "reserved.npz"),
    ]:
        d = np.load(file)
        pred = []
        alltok = []
        for i, chunk in enumerate(torch.from_numpy(d["image"]).cuda().split(80)):
            feats = [tower(x, m.branch("vision")) for x in chunk.split(20)]
            r = Replay(
                m,
                m.branch("route"),
                {k: torch.cat([v[k] for v in feats]) for k in feats[0]},
                parse(m.program),
            )
            pred.extend(r.z.argmax(1).tolist())
            alltok.extend(tokens_all(m, r.w, r.base).tolist())
        need(
            pred == read(LAB / "approved/live.json")["results"][name]["pred"],
            "prediction mismatch",
        )
        need(
            alltok == read(LAB / "precision" / (name + ".json"))["open_ids"],
            "token drift",
        )
        data[name] = int((d["label"] == np.asarray(pred)).sum())
        log(name, data[name])
    return dict(
        scene=sha(out / "orbit.png"),
        verified=data,
        styles=styles,
        heard=review,
        shuffled=shuffled,
        listen=independent,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=LAB / "DoryStudio")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--scene", type=Path)
    mode.add_argument("--song", choices=STYLES)
    mode.add_argument("--hear", type=Path)
    mode.add_argument("--photo", type=Path)
    p.add_argument("--soundtrack", choices=STYLES)
    p.add_argument("--seconds", type=int, default=6, choices=range(1, 13))
    p.add_argument("--seed", type=int, default=1194)
    a = p.parse_args()
    out = a.out
    need(
        not out.exists() and (a.scene or not a.soundtrack),
        "fresh output and scene for soundtrack required",
    )
    m = load_studio(a.model)
    out.mkdir(parents=True)
    log("loaded", m.digest)
    if a.demo:
        row = demo(m, out)
    elif a.photo:
        with Image.open(a.photo) as im:
            need(im.width * im.height < 35_000_000, "resize large input")
            x = torch.tensor(
                np.array(ImageOps.exif_transpose(im).convert("RGB")), device="cuda"
            )[None]
        cls, word = m.classify(x)
        row = dict(
            label=LABELS[int(cls[0])],
            word=m.tokenizer.decode(word.tolist()),
            input=sha(a.photo),
        )
    elif a.hear:
        row = dict(results=verdict(m, listenfile(a.hear)), input=sha(a.hear))
    else:
        row = {}
        if a.song or a.soundtrack:
            track = a.song or a.soundtrack
            x = m.album([track], a.seconds, a.seed)
            soundfile(out / "music.wav", x[0])
            row.update(
                genre=track,
                seconds=a.seconds,
                seed=a.seed,
                audio=sha(out / "music.wav"),
            )
        if a.scene:
            d = read(a.scene)
            c = m.canvas()
            save_image(c.image(d), out / "scene.png")
            row.update(scene=d, image=sha(out / "scene.png"))
            if a.soundtrack:
                row["motion"] = movie(c, d, out, a.seconds * 24, 24)
    write(out / "receipt.json", dict(model=m.digest, **row))
    log("verified receipt", out / "receipt.json")


if __name__ == "__main__":
    main()
