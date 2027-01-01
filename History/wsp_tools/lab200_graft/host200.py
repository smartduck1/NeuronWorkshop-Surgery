from base200 import *
from safetensors import safe_open
from melded import (
    require,
    DoryConfig,
    DoryForCausalLM,
    Tokenizer,
    width,
    quiet,
    physical,
    DoryRotaryEmbedding,
)
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file


def load_host(folder, device="cuda", *, stable=None):
    folder = Path(folder)
    exp = json.loads((folder / "experiment.json").read_bytes())
    path = folder / "model.safetensors"
    baked = exp.get("format") == "graft200"
    if baked:
        require(
            exp["parent"] == HASH200
            and sha(path) == exp["model"]
            and all(sha(folder / k) == v for k, v in exp["files"].items()),
            "baked model drift",
        )
    else:
        require(exp["model"] == HASH200 and sha(path) == HASH200, "model drift")
    cfg = DoryConfig.from_pretrained(str(folder.resolve()), local_files_only=True)
    cfg._attn_implementation = "eager"
    require(
        cfg.n_recurrent_loops == 2
        and cfg.intermediate_size == 7168
        and 0 < exp["extra"] <= 1024,
        "unsupported host",
    )
    with torch.device("meta"):
        model = DoryForCausalLM(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device=device)
    pending = dict(model.named_parameters())
    with safe_open(path, framework="pt") as source:
        for key in source.keys():
            if not key.startswith(("backbone.", "lm_head.")):
                continue
            k = physical(key)
            require(k in pending, "unknown or duplicate tensor " + k)
            shape = list(pending.pop(k).shape)
            if k.startswith("model.layers.0.mlp."):
                shape[int(k.endswith("down_proj.weight"))] += exp["extra"]
            if k.startswith("model.layers.35.mlp."):
                shape[int(k.endswith("down_proj.weight"))] += exp.get("last_width", 0)
            op = baked and ".mlp." in k and k.split(".")[2] in exp["blocks"]
            if op:
                shape[int(k.endswith("down_proj.weight"))] += exp["blocks"][
                    k.split(".")[2]
                ]
            x = source.get_tensor(key)
            require(
                shape == list(x.shape)
                and x.dtype == (torch.float16 if op else torch.bfloat16),
                "tensor mismatch " + k,
            )
            sub, field = k.rsplit(".", 1)
            setattr(
                model.get_submodule(sub),
                field,
                torch.nn.Parameter(
                    x.to(device, dtype=torch.float16), requires_grad=False
                ),
            )
    require(not pending, "missing parameters " + str(list(pending)[:3]))
    width(model.model.layers[0].mlp, 7168 + exp["extra"])
    if baked:
        for i, n in exp["blocks"].items():
            width(model.model.layers[int(i)].mlp, 7168 + n)
    if exp.get("last_width"):
        require(exp["last_width"] == 20, "unexpected extension")
        width(model.model.layers[-1].mlp, 7188)
    if stable is None:
        stable = True
    if stable:
        quiet(model.model.layers[0].mlp, 4)
        if exp.get("last_width"):
            quiet(model.model.layers[-1].mlp, 2)
    model.eval()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    return model, tok
