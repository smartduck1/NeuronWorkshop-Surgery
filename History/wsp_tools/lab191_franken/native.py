"""Official DoryForCausalLM on local files only. Read the final feed-forward signal without installing any additional learned module."""

import sys, os, json
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import numpy as np
import torch
from transformers import DoryForCausalLM
from tokenizers import Tokenizer


def open_model(folder, device="cuda"):
    model, info = DoryForCausalLM.from_pretrained(
        str(Path(folder).resolve()),
        dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "error_msgs", "mismatched_keys")
    ):
        raise ValueError(str(info)[:500])
    model = model.eval().to(device)
    if model.config.n_recurrent_loops != 2 or len(model.model.layers) != 36:
        raise ValueError("expected paired two-loop Dory 4B")
    return model, Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))


@torch.inference_mode()
def observe(model, embeds, layer=-1):
    out = {}
    mlp = model.model.layers[layer].mlp

    def pre(m, args):
        out["h"] = args[0].detach()

    def inside(m, args, res):
        out["z"] = args[0].detach()
        out["signal"] = res.detach()

    def actual(m, args, res):
        out["signal"] = res.detach()

    hs = [
        mlp.register_forward_pre_hook(pre),
        mlp.down_proj.register_forward_hook(inside),
        mlp.register_forward_hook(actual),
    ]
    try:
        out["residual"] = model.model(
            inputs_embeds=embeds, use_cache=False
        ).last_hidden_state
    finally:
        for h in hs:
            h.remove()
    if any(not torch.isfinite(v).all() for v in out.values()):
        raise ValueError("non-finite forward")
    return out


def digit_ids(tok):
    ids = [tok.encode(str(i), add_special_tokens=False).ids for i in range(10)]
    if not all(len(i) == 1 for i in ids):
        raise ValueError("digit mapping")
    return [i[0] for i in ids]


@torch.inference_mode()
def sample(folder):
    model, tok = open_model(folder)
    print("loaded", digit_ids(tok))
    for prompt in [
        "The capital of France is",
        "The opposite of cold is",
        "One, two, three,",
        "3 + 4 =",
    ]:
        t = torch.tensor(
            tok.encode(prompt, add_special_tokens=False).ids, device="cuda"
        )[None]
        o = observe(model, model.model.embed_tokens(t))
        logits = model.lm_head(o["residual"][:, -1, :])
        print(
            prompt,
            [tok.decode([int(i)]) for i in logits[0].topk(4).indices],
            {k: round(float(v.float().norm(dim=-1).mean()), 4) for k, v in o.items()},
        )


if __name__ == "__main__":
    sample(sys.argv[1])
