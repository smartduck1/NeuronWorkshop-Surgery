"""Cross-check generated tracks with the existing local MusiCNN tagger. The two label sets differ."""

from pathlib import Path
import json, sys, librosa, onnxruntime as rt, numpy as np

models = Path.home() / "AI/AudioAnalysis/models"
opts = rt.SessionOptions()
opts.log_severity_level = 3
opts.intra_op_num_threads = 3
net = rt.InferenceSession(
    str(models / "msd-musicnn-1.onnx"), opts, providers=["CPUExecutionProvider"]
)
labels = json.loads((models / "msd-musicnn-1.json").read_bytes())["classes"]


def score(file):
    x, _ = librosa.load(file, sr=16000)
    a = np.log10(
        1
        + 10000
        * librosa.feature.melspectrogram(
            y=x, sr=16000, n_fft=512, hop_length=256, n_mels=96
        )
    ).T.astype(np.float32)
    patches = np.stack([a[i : i + 187] for i in range(0, len(a) - 186, 93)])
    z = net.run(["activations"], {"melspectrogram": patches})[0].mean(0)
    return {labels[i]: float(z[i]) for i in z.argsort()[::-1][:5]}


if __name__ == "__main__":
    report = {p.stem: score(p) for p in sorted(Path("generated").glob("*.wav"))}
    with Path("external.json").open("x") as f:
        json.dump(report, f, indent=2)
    print({k: list(v)[:2] for k, v in report.items()})
