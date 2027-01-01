"""Same delayed-code generator used for audio likelihood classification. Includes a disjoint calibration split."""

from music194 import *
import tarfile, io, re
from scipy.signal import resample_poly


def dataset(src):
    need(src.stat().st_size == 1226192050, "wrong archive size")
    rng = np.random.default_rng(194194)
    ids = rng.permutation(100)[:20].tolist()
    audios = {}
    with tarfile.open(src, "r|gz") as stream:
        for obj in stream:
            match = re.search(r"(\w+)\.(\d{5})\.wav$", obj.name)
            if not match or not obj.isfile() or Path(obj.name).name.startswith("._"):
                continue
            label, idx = match.groups()
            idx = int(idx)
            if idx not in ids or label not in STYLES:
                continue
            need(obj.size < 4000000, "unexpected size")
            rate, wave = wavfile.read(io.BytesIO(stream.extractfile(obj).read()))
            need(rate == 22050 and wave.ndim == 1, "format drift")
            clip = wave[rate * 7 : rate * 11].astype("float32") / 32768.0
            signal = resample_poly(clip, 640, 441).astype("float32")
            need(len(signal) == 128000 and np.isfinite(signal).all(), "invalid excerpt")
            audios[idx, label] = signal
    x = np.stack([audios[i, k] for i in ids for k in STYLES])
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in x]
    need(len(set(hashes)) == len(x), "duplicate excerpt")
    return torch.from_numpy(x), ids


def summary(z, y):
    pred = z.argmax(1)
    m = torch.zeros((10, 10), dtype=torch.long)
    for a, b in zip(y, pred):
        m[a, b] += 1
    return dict(
        correct=int((pred == y).sum()),
        total=len(y),
        by_style=m.diag().tolist(),
        confusion=m.tolist(),
        pred=pred.tolist(),
    )


def calibrate(A):
    # Remove unconditional audio difficulty before fitting a style readout.
    x = A - A.mean(1, keepdim=True)
    mu = x.mean(0)
    sd = x.std(0).clamp(min=1e-5)
    x = (x - mu) / sd
    y = F.one_hot(torch.arange(len(A)) % 10, 10).float()
    mat = torch.linalg.solve(x.T @ x + 8.0 * torch.eye(10), x.T @ y)
    return dict(mean=mu, sd=sd, matrix=mat.contiguous())


def corrected(z, cal):
    return ((z - z.mean(-1, keepdim=True) - cal["mean"]) / cal["sd"]) @ cal["matrix"]


@torch.no_grad()
def run(out, mode):
    out.mkdir()
    parts = load_parts(read(GEN / "config.json"), load_file(LAB / "score.safetensors"))
    h = load_file(LAB / "style.safetensors", device="cuda")["music"]
    write(
        out / "protocol.json",
        dict(
            study=mode,
            classes=STYLES,
            condition=sha("style.safetensors"),
            weights=sha("score.safetensors"),
            duration=4,
            train=100 if mode == "recordings" else 0,
        ),
    )
    t = tick()
    allz = []
    if mode == "generated":
        for seed in [77, 405, 1731]:
            audio, codes = sample(parts, h, 200, seed)
            peaks = audio.abs().amax(-1, keepdim=True)
            audio = (audio * 0.91 / peaks.clamp_min(1.0e-5) * 32767).round() / 32768.0
            if seed == 77:
                for style, x in zip(STYLES, audio):
                    soundfile(out / (style + ".wav"), x)
            allz.append(listen(parts, h, compress(parts[1], audio)).cpu())
            log(seed, allz[-1].argmax(1).tolist())
        z = torch.cat(allz)
        write(
            out / "summary.json",
            dict(
                raw=summary(z, torch.arange(len(z)) % 10),
                scores=z.tolist(),
                seconds=tick() - t,
            ),
        )
    else:
        data, ids = dataset(LAB / "genres.tar.gz")
        log("loaded audio", len(data))
        for i, x in enumerate(data.split(10)):
            perm = torch.randperm(10, generator=torch.Generator().manual_seed(431 + i))
            z = listen(parts, h, compress(parts[1], x[perm].cuda())).cpu()[
                perm.argsort()
            ]
            allz.append(z)
            if i == 9:
                cal = calibrate(torch.cat(allz))
                save_file(cal, out / "readout.safetensors")
                write(
                    out / "lock.json",
                    dict(
                        hash=sha(out / "readout.safetensors"),
                        train=ids[:10],
                        test=ids[10:],
                        sha=sha(LAB / "genres.tar.gz"),
                    ),
                )
            if i % 4 == 0:
                log("recordings", i, round(tick() - t, 1))
        z = torch.cat(allz[10:])
        y = torch.arange(len(z)) % 10
        report = dict(
            raw=summary(z, y),
            adjusted=summary(corrected(z, cal), y),
            seconds=tick() - t,
            scores=torch.cat(allz).tolist(),
        )
        write(out / "summary.json", report)
    q = read(out / "summary.json")
    log(
        mode,
        q["raw"]["correct"],
        q.get("adjusted", {}).get("correct"),
        q["raw"]["total"],
        q["seconds"],
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
