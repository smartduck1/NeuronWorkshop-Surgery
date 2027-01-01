"""Open an isolated Dory checkpoint containing the four banks. Inference consumes the host file and tokenizer only."""

from native import DoryForCausalLM, Tokenizer, digit_ids, observe, torch, Path, np
from transformers.models.dory.modeling_dory import DoryConfig, DoryRotaryEmbedding
from safetensors import safe_open
from probe_depth import encoded
from freeze import sha
import json, re


def require(cond, message):
    if not cond:
        raise ValueError(message)


def physical(name):
    if name == "backbone.embeddings.weight":
        return "model.embed_tokens.weight"
    if name in ("lm_head.weight", "lm_head.logit_scale"):
        return name
    m = re.fullmatch(r"backbone\.layers\.(\d+)\.(.*)", name)
    require(m, "invalid file key " + name)
    i, field = int(m[1]), m[2]
    p = f"model.layers.{i // 2}."
    if field in ("attn_alpha", "mlp_alpha"):
        return p + ("lambda_2" if i % 2 else "lambda_1")
    require(field.startswith("mixer."), "invalid mixer")
    return (
        p
        + ("mlp." if i % 2 else "self_attn.")
        + field[6:].replace("g_proj.", "gate_proj.")
    )


def width(mlp, n):
    mlp.intermediate_size = n
    mlp.up_proj.out_features = mlp.gate_proj.out_features = (
        mlp.down_proj.in_features
    ) = n


def quiet(mlp, banks):
    """Run the original reduction for tokens with all added gate banks closed.

    A layer still holds one set of matrices. Nothing inspects token IDs or the task.
    A mixed batch can have a different active width per position.
    """
    import types
    import torch.nn.functional as F

    dense = mlp.forward

    def guarded(self, hidden_states):
        if self.intermediate_size == 7168:
            return dense(hidden_states)
        g = self.gate_proj.weight[7168:]
        drive = F.linear(hidden_states, g) * (self.suv_gate[7168:] * self.suv_scale)
        open_mask = (
            drive.float().unflatten(-1, (banks, -1)).mean(-1).amax(-1, keepdim=True) > 0
        )
        if open_mask.all():
            return dense(hidden_states)
        gate = F.linear(hidden_states, self.gate_proj.weight[:7168]) * (
            self.suv_gate[:7168] * self.suv_scale
        )
        up = F.linear(hidden_states, self.up_proj.weight[:7168]) * (
            self.suv_up[:7168] * self.suv_scale
        )
        old = F.linear(
            self.ffn_sub_norm(self.act_fn(gate) * up),
            self.down_proj.weight[:, :7168].contiguous(),
        )
        if not open_mask.any():
            return old
        return torch.where(open_mask, dense(hidden_states), old)

    mlp.forward = types.MethodType(guarded, mlp)


def load(folder, device="cuda", *, stable=None):
    folder = Path(folder)
    exp = json.loads((folder / "experiment.json").read_bytes())
    path = folder / "model.safetensors"
    require(sha(path) == exp["model"], "model digest mismatch")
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
            k = physical(key)
            require(k in pending, "unknown or duplicate tensor " + k)
            shape = list(pending.pop(k).shape)
            if k.startswith("model.layers.0.mlp."):
                shape[int(k.endswith("down_proj.weight"))] += exp["extra"]
            if k.startswith("model.layers.35.mlp."):
                shape[int(k.endswith("down_proj.weight"))] += exp.get("last_width", 0)
            x = source.get_tensor(key)
            require(
                shape == list(x.shape) and x.dtype == torch.bfloat16,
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


def unextend(model, layer=0):
    """Undo only in RAM, by discarding the appended rows and columns."""
    f = model.model.layers[layer].mlp
    for k, p in list(f.named_parameters()):
        parent, _, name = k.rpartition(".")
        short = (p[:, :7168] if k == "down_proj.weight" else p[:7168]).contiguous()
        setattr(
            f.get_submodule(parent),
            name,
            torch.nn.Parameter(short, requires_grad=False),
        )
    width(f, 7168)


def wiring(model, tok, spec, raw):
    # Even when a caller supplies a labeled evaluation set, remove both kinds of answers.
    spec = np.array(spec, dtype=np.int64, copy=True)
    require(
        spec.ndim == 2 and spec.shape[1] == 4 and len(spec) > 0,
        "expected rows [task, split, digit, control]",
    )
    m = spec[:, 0]
    require(np.isin(m, [0, 1, 2, 3]).all(), "unknown task")
    spec[:, 1] = 0
    spec[m < 2, 2:] = 0
    require(
        ((0 <= spec[:, 2]) & (spec[:, 2] < 10)).all()
        and (np.abs(spec[m == 2, 3]) <= 12).all()
        and np.isin(spec[m == 3, 3], range(6)).all(),
        "invalid sequence",
    )
    ids = digit_ids(tok)
    w = model.model.embed_tokens.weight
    raw = torch.as_tensor(raw, dtype=torch.float32, device=w.device)
    require(raw.shape == (len(m), 2254), "invalid media")
    raw = raw.masked_fill(torch.as_tensor(m >= 2, device=w.device)[:, None], 0)
    x = encoded(spec, raw, w[ids].float())
    return torch.cat([w[ids[0]].expand(len(x), 1, -1), x[:, None]], 1)


@torch.inference_mode()
def signal(model, tok, spec, raw):
    inputs = wiring(model, tok, spec, raw)
    return torch.cat(
        [observe(model, x, 0)["signal"][:, 1].float() for x in inputs.split(64)]
    )


if __name__ == "__main__":
    import sys

    model, tok = load(sys.argv[1])
    print(signal(model, tok, [[2, 0, 7, 3]], np.zeros((1, 2254)))[:, 10:20])
