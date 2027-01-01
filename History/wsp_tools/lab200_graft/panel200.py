"""Two disjoint CIFAR photos and an actual Speech Commands recording per decision. All labels stay outside forward inference."""

from base200 import *
import torch, numpy as np
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open


def inputs():
    p = PHOTO / "photos.npz"
    need(sha(p) == read(PHOTO / "photos.json")["panel"], "photos drift")
    z = np.load(p)
    speech = SOUND / "recordings/speech.safetensors"
    meta = read(SOUND / "recordings/speech.json")
    need(sha(speech) == meta["sha"], "speech drift")
    visual = load_file(PHOTO / "features.safetensors")["v21"]
    # Layer 2 precedes the Whisper layer 3 MLP donor. Mean state only.
    audio = load_file(speech)["features"][:, 768:1152].contiguous()
    return visual, audio, z, meta["records"]


def build(dest):
    dest.mkdir()
    visual, audio, data, meta = inputs()
    speakers = {}
    seen = {}
    for r in meta:
        s = Path(r["key"]).name.split("_nohash_")[0]
        need(speakers.setdefault(s, r["split"]) == r["split"], "speaker overlap")
        need(
            seen.setdefault(r["digest"], r["split"]) == r["split"],
            "duplicate recording in different splits",
        )
    rng = np.random.default_rng(430839)
    train = data["split"] == 0
    voicefit = np.array([r["split"] == 0 and r["label"] in (0, 1) for r in meta])
    vbase = visual[train].mean(0)
    abase = audio[voicefit].mean(0)
    values = {"vbase": vbase, "abase": abase}
    report = dict(
        classes=read(PHOTO / "photos.json")["classes"],
        features=sha(PHOTO / "features.safetensors"),
        audios=sha(SOUND / "recordings/speech.safetensors"),
        input="Two CLIP 21 class states plus a Whisper 2 time average. Subtract training means, normalize separately, stack, add a constant channel. No class or transcript in input.",
        seed=430839,
        parent=HASH200,
    )
    exclude = set()
    for split, vid, aid, count in [
        ("train", 0, 0, 2560),
        ("dev", 1, 1, 160),
        ("test", 3, 2, 300),
    ]:
        index = np.where(data["split"] == vid)[0]
        bins = [
            np.array(
                [j for j, r in enumerate(meta) if r["split"] == aid and r["label"] == k]
            )
            for k in [0, 1]
        ]
        for group in bins:
            rng.shuffle(group)

        def pairs():
            # Each permutation uses every available photograph at most once.
            labels = data["label"]
            perm = rng.permutation(index)
            buckets = [perm[labels[perm] == k] for k in rng.permutation(10)]
            a = np.concatenate(buckets[:5])
            b = np.concatenate(buckets[5:])
            shift = rng.permutation(len(a))
            a = a[shift]
            b = b[rng.permutation(len(b))]
            flip = rng.integers(0, 2, len(a))
            return np.stack([np.where(flip, b, a), np.where(flip, a, b)], 1)

        if split == "dev":
            # Use the second, disjoint validation partition as well.
            index = np.where(np.isin(data["split"], [1, 2]))[0]
        pair = np.concatenate(
            [pairs() for _ in range((count * 2 + len(index) - 1) // len(index))]
        )[:count]
        pair = np.repeat(pair, 2, axis=0)
        voices = np.stack([np.resize(bins[k], count) for k in [0, 1]], 1).reshape(-1)
        v = F.normalize(visual[pair] - vbase, dim=-1)
        a = F.normalize(audio[voices] - abase, dim=-1)
        x = torch.cat([v.flatten(1), a, torch.ones(len(a), 1) * 0.6], 1)
        x = F.pad(x, (0, 2560 - x.shape[1]))
        y = torch.tensor(data["label"][pair], dtype=torch.long)
        side = torch.tensor([meta[i]["label"] for i in voices])
        need(
            (y[:, 0] != y[:, 1]).all() and (x[::2, :2048] == x[1::2, :2048]).all(),
            "paired design",
        )
        need(not exclude.intersection(pair.flatten().tolist()), "photo overlap")
        exclude.update(pair.flatten().tolist())
        target = y[torch.arange(len(x)), side]
        for k, t in dict(
            x=x,
            images=torch.tensor(pair),
            voices=torch.tensor(voices),
            y=y,
            side=side,
            target=target,
        ).items():
            values[split + "_" + k] = t.contiguous()
        report[split] = dict(
            n=len(x),
            unique_images=len(set(pair.flatten())),
            unique_voices=len(set(voices)),
            speakers=len(
                set(Path(meta[int(i)]["key"]).name.split("_nohash_")[0] for i in voices)
            ),
        )
    save_file(values, dest / "panel.safetensors")
    report["panel"] = sha(dest / "panel.safetensors")
    write(dest / "lock.json", report)
    print(report)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
