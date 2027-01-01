"""Select the strongest noise filter that keeps detector hits on the validation set. Report each operating point on separate recordings."""

from filter198 import *
from safetensors.torch import load_file


@torch.no_grad()
def sweep(out):
    torch.set_num_threads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    ref = ort.InferenceSession(
        str(KIT.parent / "models/vad/silero_vad.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    net = VoiceFilter().eval()
    net.load_state_dict(load_file(FLOW / "voicefilter/weights.safetensors"))

    def examples():
        for fold, tag, key, w in batches():
            if fold:
                yield fold, tag, key, w
        count = collections.Counter()
        with zipfile.ZipFile(SITE / "commands.zip") as archive:
            for z in read(SITE / "recordings/speech.json")["records"]:
                if z["split"] != 2:
                    continue
                key = z["key"]
                count[z["label"]] += 1
                if 16 < count[z["label"]] <= 48:
                    yield 3, "speech", key, mono(io.BytesIO(archive.read(key)))

    scores = []
    for fold, tag, key, w in examples():
        h = c = np.zeros((2, 1, 64), "f")
        values = []
        for v in np.pad(w, (1600, 4608))[: ((len(w) + 6208) // 512) * 512].reshape(
            -1, 1, 512
        ):
            y, h, c = ref.run(None, dict(x=v, h=h, c=c))
            values.append(
                np.concatenate([h.reshape(-1), np.tanh(c.reshape(-1)), y.flatten()])
            )
        z = np.stack(values)
        valid = (
            np.convolve((z[:, -1] >= 0.55).astype(int), np.ones(4), "full")[: len(z)]
            == 4
        )
        q = net(torch.from_numpy(z)).sigmoid()[:, 0].numpy()
        scores.append(
            dict(
                fold=fold,
                tag=tag,
                key=key,
                score=float(q[valid].max()) if valid.any() else -1,
            )
        )
    choices = [
        0,
        0.001,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.75,
        0.8,
        0.9,
    ]

    def hits(t, f, kind):
        return sum(
            r["score"] > t for r in scores if r["fold"] == f and r["tag"] == kind
        )

    chosen = max(t for t in choices if hits(t, 1, "speech") == hits(0, 1, "speech"))
    report = [
        dict(
            threshold=t,
            count=[[hits(t, f, k) for k in ["speech", "sounds"]] for f in [1, 2, 3]],
        )
        for t in choices
    ]
    print("selected", chosen, report)
    write(out, dict(chosen=chosen, report=report, scores=scores))


if __name__ == "__main__":
    sweep(Path(sys.argv[1]))
