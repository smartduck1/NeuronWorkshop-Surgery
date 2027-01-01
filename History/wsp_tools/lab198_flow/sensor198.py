"""Check the actual transplanted detector on all folds in the confidence sweep, including the extra commands."""

from sweep198 import *
from voicegate198 import VoiceGate


@torch.no_grad()
def run(out):
    torch.set_num_threads(2)
    data = read(FLOW / "sensitivity.json")
    detector = VoiceGate().eval()
    detector.load_state_dict(load_file(FLOW / "detector/weights.safetensors"))
    filt = VoiceFilter().eval()
    filt.load_state_dict(load_file(FLOW / "voicefilter/weights.safetensors"))
    report = collections.Counter()
    drift = []
    for tag, name, prefix in [
        ("speech", "commands.zip", ""),
        ("sounds", "sounds.zip", "ESC-50-master/audio/"),
    ]:
        rows = [r for r in data["scores"] if r["tag"] == tag]
        with zipfile.ZipFile(SITE / name) as archive:
            for start in range(0, len(rows), 32):
                group = rows[start : start + 32]
                waves = [
                    np.pad(
                        mono(io.BytesIO(archive.read(prefix + r["key"]))), (1600, 4608)
                    )
                    for r in group
                ]
                frames = max(map(len, waves)) // 512
                samples = torch.from_numpy(
                    np.stack(
                        [
                            np.pad(x, (0, frames * 512 + 512 - len(x)))[: frames * 512]
                            for x in waves
                        ]
                    )
                ).reshape(len(group), frames, 512)
                state = None
                active = torch.zeros(len(group), dtype=torch.int32)
                best = torch.full((len(group),), -1.0)
                n = torch.tensor([len(x) // 512 for x in waves])
                for j in range(frames):
                    p, state = detector(samples[:, j], state)
                    active = (p.flatten() >= 0.55) * (active + 1)
                    q = filt(state_vector(p, state)).flatten().sigmoid()
                    best = torch.where(
                        (active >= 4) & (j < n), torch.maximum(best, q), best
                    )
                for r, s in zip(group, best.tolist()):
                    for cut in [0.0, 0.05, 0.75]:
                        report[f"{tag}/{r['fold']}/{cut}"] += int(s > cut)
                        if (r["score"] > cut) != (s > cut):
                            drift.append([r["key"], cut, r["score"], s])
    print(report, "differences", len(drift))
    write(out, dict(hits=report, drift=drift))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
