"""Feature capture from real human speech, sound recordings and music. No transcripts in model inputs."""

from ears196 import *
from music194 import STYLES
import tarfile, csv, zipfile, re, hashlib


def speech():
    src = SITE / "commands.zip"
    need(
        sha(src) == "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0",
        "speech archive drift",
    )
    with zipfile.ZipFile(src) as z:
        for path in sorted(z.namelist()):
            if not path.startswith("mini_speech_commands/") or not path.endswith(
                ".wav"
            ):
                continue
            _, word, key = path.split("/")
            speaker = key.split("_nohash_")[0]
            bucket = (
                int(hashlib.sha256(("wsp196:" + speaker).encode()).hexdigest(), 16)
                % 100
            )
            fold = 0 if bucket < 70 else 1 if bucket < 82 else 2
            yield path, WORDS.index(word), fold, window(mono(io.BytesIO(z.read(path))))


def sounds():
    with zipfile.ZipFile(SITE / "sounds.zip") as z:
        rows = list(
            csv.DictReader(
                z.read("ESC-50-master/meta/esc50.csv").decode("utf-8-sig").splitlines()
            )
        )
        keep = [x for x in rows if x["esc10"].lower() == "true"]
        names = sorted({x["category"] for x in keep})
        need(len(keep) == 400 and len(names) == 10, "wrong ESC subset")
        log(names)
        for row in keep:
            key = row["filename"]
            x = mono(io.BytesIO(z.read("ESC-50-master/audio/" + key)))
            y = np.pad(x[:81920], (0, 81920 - min(81920, len(x))))
            yield key, 8 + names.index(row["category"]), max(int(row["fold"]) - 3, 0), y


def songs():
    ids = read(LAB / "recordings/lock.json")
    allowed = [x for x in range(100) if x not in ids["train"] + ids["test"]]
    rng = np.random.default_rng(6150)
    rows = rng.permutation(allowed).tolist()
    with tarfile.open(LAB / "genres.tar.gz", "r|gz") as archive:
        for file in archive:
            m = re.search(r"(\w+)\.(\d{5})\.wav$", file.name)
            if not m or not file.isfile() or Path(file.name).name.startswith("._"):
                continue
            label, k = m.groups()
            k = int(k)
            if k not in rows or label not in STYLES:
                continue
            need(file.size < 4000000, "size drift")
            order = rows.index(k)
            fold = 0 if order < 56 else 1 if order < 66 else 2
            data = archive.extractfile(file).read()
            # Fixed excerpt with guard for short files.
            if data[:4] not in (b"RIFF", b"RIFX", b"RF64"):
                log("excluded invalid WAV", file.name, hashlib.sha256(data).hexdigest())
                continue
            rate, x = wavfile.read(io.BytesIO(data))
            a = resample_poly(
                x[rate * 5 : rate * 11].astype("float32") / 32768, 16000, rate
            )
            yield (
                file.name,
                18 + STYLES.index(label),
                fold,
                np.pad(a[:81920], (0, 81920 - min(81920, len(a)))),
            )


@torch.no_grad()
def run(dest, names):
    dest.mkdir()
    model = speech_bank()
    mel = filters().cuda()
    log("loaded acoustic donor")
    for name in names:
        entries = []
        clips = []
        features = []

        def flush():
            if not clips:
                return
            waves = torch.tensor(np.stack(clips), device="cuda")
            h = acoustic(model.model.encoder, mel, waves.reshape(-1, 20480))
            features.append(h.view(len(waves), -1, h.size(1)).mean(1).cpu())
            clips.clear()

        for path, label, fold, wave in dict(speech=speech, sounds=sounds, songs=songs)[
            name
        ]():
            entries.append(
                dict(
                    key=path,
                    label=label,
                    split=fold,
                    digest=hashlib.sha256(wave.tobytes()).hexdigest(),
                )
            )
            clips.append(wave)
            if len(clips) * len(wave) >= 20480 * 80:
                flush()
        flush()
        dst = dest / (name + ".safetensors")
        save_file({"features": torch.cat(features)}, dst)
        write(
            dest / (name + ".json"),
            dict(records=entries, sha=sha(dst), source=sha(__file__)),
        )
        log(name, len(entries), len(set(x["digest"] for x in entries)))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
