"""Record Dory layer visits and CLIP image, class and full-text features. No truth labels in image inputs."""

from base193 import *
from joint192 import load_joint, torch
import torch.nn.functional as F, numpy as np
from safetensors.torch import load_file, save_file
from safetensors import safe_open

VISITS = list(range(8)) + list(range(8, 28)) * 2 + list(range(28, 36))
SHAPES = [
    "star",
    "heart",
    "moon",
    "cloud",
    "bolt",
    "ring",
    "diamond",
    "flower",
    "drop",
    "tree",
    "apple",
    "fish",
]
COLORS = ["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink"]


def hname(i):
    return f"h{i:02d}"


def tokens(m, ls):
    ids = [m.tokenizer.encode(" " + s, add_special_tokens=False).ids for s in ls]
    need(all(len(x) == 1 for x in ids), str(dict(zip(ls, ids))))
    return torch.tensor([x[0] for x in ids], device="cuda")


def media(m, x):
    ids = m.tokenizer.encode("A photo of", add_special_tokens=False).ids
    prompt = m.model.embed_tokens.weight[ids]
    return torch.cat(
        [
            prompt.expand(len(x), -1, -1),
            F.pad(F.normalize(x.float(), dim=-1), (0, 1536))[:, None].half(),
        ],
        1,
    )


def language(m, words):
    t = m.tokenizer
    ids = [t.encode("Draw a " + s, add_special_tokens=False).ids for s in words]
    n = max(map(len, ids))
    tokens = torch.tensor([p + [0] * (n - len(p)) for p in ids], device="cuda")
    state = m.model(input_ids=tokens, use_cache=False).last_hidden_state
    return state[torch.arange(len(ids)), [len(p) - 1 for p in ids]].float()


@torch.no_grad()
def collect(model, features, output):
    need(not output.exists(), "choose new capture")
    m = load_joint(model)
    ids = tokens(m, LABELS)
    f = load_file(features, device="cuda")
    # Frozen mapping into the existing Dory embedding width.
    eye = f["eye"]
    with safe_open(features, framework="pt") as handle:
        need(handle.metadata()["panel"] == sha("photos.npz"), "wrong panel")
    center = eye[np.load("photos.npz")["split"] == 0].mean(0)
    X = media(m, eye - center)
    edges = [3, 7, 13, 19, 27, 33, 39, 47, 51, 54, 55]
    record = {hname(i): [] for i in edges}
    hooks = []
    visit = []

    def hook(j):
        def save(module, args, y):
            k = len(visit)
            visit.append(j)
            if k in edges:
                record[hname(k)].append(y[:, -1].float().cpu())

        return save

    for j, layer in enumerate(m.model.layers):
        hooks.append(layer.register_forward_hook(hook(j)))
    try:
        for i, b in enumerate(X.split(80)):
            visit.clear()
            m.model(inputs_embeds=b, use_cache=False)
            need(visit == VISITS, str(visit))
            if i % 8 == 0:
                log(i, len(eye))
    finally:
        for a in hooks:
            a.remove()
    result = {k: torch.cat(v) for k, v in record.items()}
    result["class_ids"] = ids.cpu()
    result["photo_center"] = center.cpu()
    result["text_shape"] = language(m, SHAPES).cpu()
    result["text_color"] = language(m, COLORS).cpu()
    result["label_states"] = language(m, LABELS).cpu()
    result["vocab"] = m.lm_head.weight[ids].float().cpu()
    result["scale"] = (
        m.lm_head.logit_scale[ids].float().cpu() * m.lm_head.logit_scale_factor
    )
    save_file(result, output, metadata={"features": sha(features), "host": m.digest})
    log("saved", output, list(result), tuple(X.shape))


if __name__ == "__main__":
    collect(*(Path(x) for x in sys.argv[1:]))
