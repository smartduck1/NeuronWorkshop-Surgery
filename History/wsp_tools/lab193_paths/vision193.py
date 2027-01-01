"""Frozen CLIP ViT-L/14 vision weights, with intermediate residuals addressable by layer."""

from base193 import *
import numpy as np
import torch, torch.nn.functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open


def project(x, w, p):
    return F.linear(x, w[p + ".weight"], w[p + ".bias"])


def norm(x, w, p):
    return F.layer_norm(x, (1024,), w[p + ".weight"], w[p + ".bias"], eps=1e-5)


def resized(x):
    x = F.interpolate(
        x.permute(0, 3, 1, 2).float() / 255,
        size=224,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)
    return (
        (x - x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None])
        / x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    ).half()


def tower(x, w):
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
    out = {}
    for i in range(24):
        p = f"encoder.layers.{i}."
        a = norm(h, w, p + "layer_norm1")
        q, k, v = [
            project(a, w, p + "self_attn." + name + "_proj")
            .view(len(x), 257, 16, 64)
            .transpose(1, 2)
            for name in "qkv"
        ]
        a = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(len(x), 257, 1024)
        )
        h = h + project(a, w, p + "self_attn.out_proj")
        a = project(norm(h, w, p + "layer_norm2"), w, p + "mlp.fc1")
        h = h + project(a * torch.sigmoid(1.702 * a), w, p + "mlp.fc2")
        if i in (5, 11, 17, 21, 23):
            out["v" + str(i)] = h[:, 0].float()
            out["p" + str(i)] = h[:, 1:].float().mean(1)
    out["eye"] = norm(h[:, 0], w, "post_layernorm").float()
    return out


def weights(file, device="cuda"):
    with safe_open(file, framework="pt") as f:
        return {
            k[13:]: f.get_tensor(k).to(device=device, dtype=torch.float16)
            for k in f.keys()
            if k.startswith("vision_model.") and not k.endswith("position_ids")
        }


@torch.inference_mode()
def main(panel, out):
    need(not out.exists(), "new features file")
    file = VIS / "clip_vision/clip-vit-large-patch14.safetensors"
    d = np.load(panel)
    x = torch.from_numpy(d["image"]).cuda()
    w = weights(file)
    chunks = []
    start = tick()
    for i, b in enumerate(x.split(24)):
        chunks.append(tower(b, w))
        if i % 16 == 0:
            log(i, len(x), round(tick() - start, 2))
    data = {k: torch.cat([c[k] for c in chunks]).cpu() for k in chunks[0]}
    need(all(torch.isfinite(v).all() for v in data.values()), "bad activations")
    save_file(data, out, metadata={"panel": sha(panel), "donor": sha(file)})
    log("seconds", tick() - start)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
