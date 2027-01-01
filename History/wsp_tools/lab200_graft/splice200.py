"""Direct editing of five existing Dory tensors per site. There is no runtime forward hook."""

from capture200 import *

KEYS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight", "suv_gate", "suv_up")


def refs(mlp):
    return [
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        mlp.suv_gate,
        mlp.suv_up,
    ]


def word_ids(tok):
    seq = [
        tok.encode(" " + s, add_special_tokens=False).ids
        for s in read(LAB200 / "paired/lock.json")["classes"]
    ]
    need(all(len(s) == 1 for s in seq), "not single words")
    return torch.tensor([s[0] for s in seq])


def groups(state):
    return sorted(set(int(k.split(".")[0]) for k in state))


def section(state, i):
    return {
        k.split(".", 1)[1]: v for k, v in state.items() if k.startswith(str(i) + ".")
    }


def put(state, i, parts, idx=None):
    for name, p in zip(KEYS, parts, strict=True):
        state[f"{i}.{name}"] = p.half().cpu().contiguous().clone()
    if idx is not None:
        state[f"{i}.indices"] = idx.cpu().contiguous().clone()


def replace(mlp, k, w):
    owner, k = (mlp.get_submodule(k.split(".")[0]), "weight") if "." in k else (mlp, k)
    setattr(owner, k, torch.nn.Parameter(w.contiguous(), requires_grad=False))


@torch.no_grad()
def operate(m, state, sites=None, undo=False):
    """In-place install. Return a rollback journal. For appends undo truncates back to the recorded native width."""
    journal = {}
    for i in groups(state) if sites is None else sites:
        need(0 < i < 35, "unavailable block")
        b = section(state, i)
        mlp = m.model.layers[i].mlp
        if undo and "truncate" in b:
            n = int(b["truncate"])
            need(n == 7168 and mlp.intermediate_size > n, "append mismatch")
            for k, v in zip(KEYS, refs(mlp)):
                replace(mlp, k, v.narrow(int(k == KEYS[2]), 0, n).clone())
            width(mlp, n)
            continue
        need(mlp.intermediate_size == 7168, "unexpected width")
        idx = b.get("indices")
        n = len(b["suv_gate"])
        need(0 < n <= 12288, "unstable width")
        if idx is not None:
            need(
                idx.dtype == torch.long
                and len(idx) == n
                and idx.unique().numel() == n
                and idx.min() >= 0
                and idx.max() < 7168,
                "bad index",
            )
            idx = idx.to(mlp.suv_up.device)
        parts = [b[k] for k in KEYS]
        for t, shape in zip(parts, [(n, 2560), (n, 2560), (2560, n), (n,), (n,)]):
            need(
                t.dtype == torch.float16
                and tuple(t.shape) == shape
                and torch.isfinite(t).all(),
                "bad edit",
            )
        if idx is None:
            journal[f"{i}.truncate"] = torch.tensor(7168)
        else:
            put(
                journal,
                i,
                [
                    v.index_select(int(k == KEYS[2]), idx)
                    for k, v in zip(KEYS, refs(mlp))
                ],
                idx,
            )
        for k, v, t in zip(KEYS, refs(mlp), parts):
            dim = int(k == KEYS[2])
            if idx is None:
                replace(mlp, k, torch.cat([v, t.to(v)], dim))
            else:
                v.index_copy_(dim, idx, t.to(v))
        if idx is None:
            width(mlp, n + 7168)
    return journal


def restore(m, journal):
    operate(m, journal, undo=True)


def patch(path):
    path = Path(path)
    meta = read(path / "surgery.json")
    need(
        meta["parent"] == HASH200
        and sha(path / "weights.safetensors") == meta["weights"],
        "bad checkpoint",
    )
    return load_file(path / "weights.safetensors")


def trace(m, x, layer, batch=192):
    """Research only. Stop at the first visit of a named MLP."""
    out = []

    class Stop(Exception):
        pass

    def hook(_, args):
        out.append(args[0][:, 0].cpu())
        raise Stop()

    handle = m.model.layers[layer].mlp.register_forward_pre_hook(hook)
    try:
        for ch in x.split(batch):
            try:
                m.model(inputs_embeds=ch[:, None].cuda().half(), use_cache=False)
            except Stop:
                pass
    finally:
        handle.remove()
    return torch.cat(out).cuda().float()


def rank(z, y):
    return round(float((z.argmax(1) == y.argmax(1)).float().mean()), 4)


@torch.no_grad()
def respond(m, x, batch=100):
    ans = []
    for xx in x.split(batch):
        logits = m(inputs_embeds=xx[:, None].cuda().half(), use_cache=False).logits[
            :, -1
        ]
        need(torch.isfinite(logits).all(), "nonfinite logits")
        ans.append(logits.argmax(1).cpu())
    return torch.cat(ans)


def score(pred, ids, d, split):
    right = pred == ids[d[split + "_target"]]
    return dict(
        hits=int(right.sum()),
        pairs=int(right.view(-1, 2).all(1).sum()),
        n=len(pred),
        class_word=int(torch.isin(pred, ids).sum()),
    )
