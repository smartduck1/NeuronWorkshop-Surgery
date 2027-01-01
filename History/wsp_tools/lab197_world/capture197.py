"""Decode the same side-view camera for all drops. Exclude all other scenarios."""

from base197 import *
import av, tarfile, io, numpy as np, concurrent.futures, collections
from scipy.signal import resample_poly


def convert(src, frames=24, samples=12800):
    key, start, size = src
    with (WORLD / "phys.tar").open("rb") as f:
        f.seek(start)
        bits = f.read(size)
    rgb = []
    wav = []
    try:
        with av.open(io.BytesIO(bits)) as c:
            v = c.streams.video[0]
            a = c.streams.audio[0]
            v.codec_context.thread_count = 1
            rate = a.rate
            fps = float(v.average_rate)
            for frame in c.decode(video=0, audio=0):
                if isinstance(frame, av.VideoFrame):
                    if len(rgb) < 27:
                        rgb.append(frame.reformat(128, 72, format="rgb24").to_ndarray())
                else:
                    wav.append(frame.to_ndarray().mean(0))
                if len(rgb) >= 27 and len(wav) * 1024 >= rate:
                    break
        sound = resample_poly(np.concatenate(wav), 16000, rate).astype("float32")
        if abs(fps - 30) > 0.3 or len(rgb) < frames or len(sound) < samples:
            return key, None, (fps, len(rgb), len(sound))
        return key, np.stack(rgb[:frames]), sound[:samples]
    except Exception as exc:
        return key, None, str(exc)


def index():
    with tarfile.open(WORLD / "phys.tar") as t:
        src = [
            (x.name, x.offset_data, x.size)
            for x in t
            if x.isfile()
            and x.name.startswith("phys101/scenarios/fall/")
            and x.name.endswith("Camera_1.mp4")
        ]
    return sorted(src)


def prepare(folder):
    folder.mkdir()
    source = index()
    keys = []
    imgs = []
    snd = []
    skipped = {}
    log(
        "source clips",
        len(source),
        collections.Counter(k.split("/")[3].rsplit("_", 1)[0] for k, _, _ in source),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as workers:
        for i, (k, v, w) in enumerate(workers.map(convert, source)):
            if v is None:
                skipped[k] = w
                continue
            keys.append(k)
            imgs.append(v)
            snd.append(w)
            if not i % 100:
                log("decoded", i)
    need(len(keys) > 120, "not enough measurements")
    wave = np.stack(snd)
    image = np.stack(imgs)
    with (folder / "clips.npz").open("xb") as f:
        np.savez(f, video=image, audio=wave)
    write(
        folder / "source.json",
        dict(
            keys=keys,
            skipped=skipped,
            script=sha(__file__),
            sha=sha(folder / "clips.npz"),
            source="https://phys101.csail.mit.edu/data/phys101_v1.0.tar",
        ),
    )
    log(
        "kept",
        len(keys),
        "skipped",
        len(skipped),
        "largest amplitude time",
        np.quantile(abs(wave).argmax(1) / 16000, [0, 0.05, 0.5, 0.95, 1]),
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
