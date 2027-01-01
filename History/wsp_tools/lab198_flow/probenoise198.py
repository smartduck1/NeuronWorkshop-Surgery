"""Compare onset policies on recorded speech, environmental sounds, null inputs and generated voices."""

from noise198 import *
import io, zipfile, onnxruntime as ort, collections


def clips():
    for key, archive, prefix in [
        ("speech", "commands.zip", ""),
        ("sounds", "sounds.zip", "ESC-50-master/audio/"),
    ]:
        with zipfile.ZipFile(SITE / archive) as f:
            items = read(SITE / "recordings" / (key + ".json"))["records"]
            groups = collections.Counter()
            for z in items:
                if z["split"] != 2 or groups[z["label"]] >= 8:
                    continue
                groups[z["label"]] += 1
                yield key, z["key"], mono(io.BytesIO(f.read(prefix + z["key"])))
    root = FLOW.parent.parent / "outputs/DorySense-196/media"
    for f in [*root.glob("voice?.wav"), FLOW / "duplex/interrupt.wav"]:
        yield "generated", f.name, mono(f)
    for f in [root / "classical.wav", root / "jazz.wav", root / "impacts.wav"]:
        yield "other", f.name, mono(f)
    yield "other", "silence", np.zeros(32000, "f")
    yield (
        "other",
        "noise",
        np.random.default_rng(198).normal(0, 0.05, 32000).astype("f"),
    )
    for k in ["p_ring", "m_coin", "p_doll"]:
        yield "other", k, mono(WORLD / f"revised/{k}/observed.wav")


def test(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    ref = ort.InferenceSession(
        str(KIT.parent / "models/vad/silero_vad.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    items = []
    for key, name, wave in clips():
        p = []
        h = c = np.zeros((2, 1, 64), "f")
        for v in np.pad(wave, (1600, 16000))[
            : ((len(wave) + 17600) // 512) * 512
        ].reshape(-1, 1, 512):
            y, h, c = ref.run(None, dict(x=v, h=h, c=c))
            p.append(y.item())
        items.append(dict(group=key, name=name, voice=p))
    write(path, items)
    for limit, n in [
        (0.55, 4),
        (0.8, 5),
        (0.9, 6),
        (0.95, 6),
        (0.95, 8),
        (0.98, 8),
        (0.98, 10),
    ]:
        counts = collections.Counter()
        other = []
        for row in items:
            active = (
                np.convolve(
                    (np.array(row["voice"]) > limit).astype(int), np.ones(n), "valid"
                )
                == n
            )
            if active.any():
                counts[row["group"]] += 1
                if row["group"] == "other":
                    other.append(row["name"])
        print(limit, n, counts, other)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
