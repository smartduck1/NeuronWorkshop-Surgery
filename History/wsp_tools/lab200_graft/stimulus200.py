"""Raw pixels and sampled sound to a single state. No class names or transcripts."""

from splice200 import *
from ears196 import acoustic, mono, window
from vision193 import resized, project, norm
from transformers.models.whisper.modeling_whisper import WhisperConfig, WhisperEncoder
import io, zipfile, hashlib, numpy as np


def camera_prefix(x, w):
    h = (
        F.conv2d(resized(x), w["embeddings.patch_embedding.weight"], stride=14)
        .flatten(2)
        .transpose(1, 2)
    )
    h = (
        torch.cat([w["embeddings.class_embedding"].expand(len(x), 1, 1024), h], 1)
        + w["embeddings.position_embedding.weight"]
    )
    h = norm(h, w, "pre_layrnorm")
    for i in range(22):
        p = f"encoder.layers.{i}."
        a = norm(h, w, p + "layer_norm1")
        q, k, v = [
            project(a, w, p + "self_attn." + z + "_proj")
            .view(len(x), 257, 16, 64)
            .transpose(1, 2)
            for z in "qkv"
        ]
        a = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(len(x), 257, 1024)
        )
        h = h + project(a, w, p + "self_attn.out_proj")
        a = project(norm(h, w, p + "layer_norm2"), w, p + "mlp.fc1")
        h = h + project(a * torch.sigmoid(1.702 * a), w, p + "mlp.fc2")
    return h[:, 0].float()


def frontkey(k):
    if k.startswith("vision."):
        return (
            k.startswith("vision.embeddings.")
            or k.startswith("vision.pre_layrnorm.")
            or (k.startswith("vision.encoder.layers.") and int(k.split(".")[3]) < 22)
        )
    if k.startswith("sense.whisper.model.encoder."):
        return ".layers." not in k or int(k.split(".layers.")[1].split(".")[0]) < 3
    return k == "sense.filters"


def sensors(folder, centers=None):
    config = WhisperConfig(**read(folder / "whisper-config.json"))
    config._attn_implementation = "eager"
    config.encoder_layers = 3
    ear = WhisperEncoder(config)
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        w = {k: f.get_tensor(k).cuda() for k in f.keys() if frontkey(k)}
        if centers is None:
            centers = {k: f.get_tensor("center." + k) for k in ("vbase", "abase")}
    ear.load_state_dict(
        {
            k.removeprefix("sense.whisper.model.encoder."): v.cpu()
            for k, v in w.items()
            if k.startswith("sense.whisper.")
        },
        strict=True,
    )
    return (
        {k[7:]: v for k, v in w.items() if k.startswith("vision.")},
        ear.eval().cuda().half(),
        w["sense.filters"],
        centers["vbase"].cuda(),
        centers["abase"].cuda(),
    )


@torch.no_grad()
def observe_pair(prefixes, photos, waves):
    vis, ear, mel, vbase, abase = prefixes
    v = F.normalize(camera_prefix(photos.flatten(0, 1).cuda(), vis) - vbase).reshape(
        len(photos), 2048
    )
    a = F.normalize(acoustic(ear, mel, waves.cuda())[:, 768:1152] - abase)
    return F.pad(torch.cat([v, a, a.new_full((len(a), 1), 0.6)], 1), (0, 127)).cpu()


def raws(d, split, slice_):
    file = PHOTO / "photos.npz"
    need(sha(file) == read(PHOTO / "photos.json")["panel"], "photo mismatch")
    img = np.load(file)["image"]
    r = read(SOUND / "recordings/speech.json")["records"]
    with zipfile.ZipFile(SOUND / "commands.zip") as z:
        clips = []
        for j in d[split + "_voices"][slice_]:
            row = r[int(j)]
            x = window(mono(io.BytesIO(z.read(row["key"]))))
            need(
                hashlib.sha256(x.tobytes()).hexdigest() == row["digest"],
                "waveform mismatch",
            )
            clips.append(x)
    return torch.tensor(img[d[split + "_images"][slice_].numpy()]), torch.tensor(
        np.stack(clips)
    )


@torch.no_grad()
def reencode(prefixes, d, split, n):
    photo, wave = raws(d, split, slice(n))
    return torch.cat(
        [observe_pair(prefixes, p, w) for p, w in zip(photo.split(10), wave.split(10))]
    )


if __name__ == "__main__":
    d = dataset()
    x = reencode(sensors(PARENT200, d), d, "dev", 20)
    log("max change", float((x - d["dev_x"][:20]).abs().max()))
