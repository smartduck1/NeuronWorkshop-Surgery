"""Materialize a standalone sensory Dory. No graft delta, teacher, source model or dataset is needed at inference."""

from stimulus200 import *


def cook(model, checkpoint, out):
    out.mkdir()
    src = model / "model.safetensors"
    need(sha(src) == HASH200, "parent mismatch")
    state = patch(checkpoint)
    meta = read(checkpoint / "surgery.json")
    files = {}
    for k in [
        "config.json",
        "whisper-config.json",
        "tokenizer.json",
        "generation_config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ]:
        clone(model / k, out / k)
        files[k] = sha(out / k)
    dest = out / "model.safetensors"
    blocks = {
        str(i): 0 if str(i) + ".indices" in state else len(state[str(i) + ".suv_up"])
        for i in groups(state)
    }
    seen = set()
    with safe_open(src, framework="pt") as f:
        w = {}
        for k in f.keys():
            if not (frontkey(k) or k.startswith(("backbone.", "lm_head."))):
                continue
            t = f.get_tensor(k)
            if k.startswith("backbone."):
                name = physical(k)
                if ".mlp." in name and name.split(".")[2] in blocks:
                    i = name.split(".")[2]
                    sub = name.split(".mlp.")[1]
                    key = i + "." + sub
                    part = state[key]
                    dim = int(sub == "down_proj.weight")
                    t = t.half()
                    if blocks[i]:
                        t = torch.cat([t, part], dim)
                    else:
                        t.index_copy_(dim, state[i + ".indices"], part)
                    seen.add(key)
            w[k] = t.contiguous()
        need(
            seen == set(state) - {s for s in state if s.endswith(".indices")},
            "unconsumed edits",
        )
        d = dataset()
        for k in ["vbase", "abase"]:
            w["center." + k] = d[k]
        log("writing", sum(t.numel() for t in w.values()), "scalars")
        save_file(
            w,
            dest,
            metadata={
                "parent": HASH200,
                "delta": meta["weights"],
                "format": "graft200",
            },
        )
    with safe_open(dest, framework="pt") as f:
        for k in f.keys():
            if not k.startswith("backbone."):
                continue
            name = physical(k)
            if ".mlp." in name and name.split(".")[2] in blocks:
                i = name.split(".")[2]
                sub = name.split(".mlp.")[1]
                dim = int(sub == "down_proj.weight")
                full = f.get_tensor(k)
                actual = (
                    full.narrow(dim, 7168, blocks[i])
                    if blocks[i]
                    else full.index_select(dim, state[i + ".indices"])
                )
                need(
                    torch.equal(actual, state[i + "." + sub]), "serialization mismatch"
                )
    summary = dict(
        format="graft200",
        parent=HASH200,
        delta=meta["weights"],
        model=sha(dest),
        blocks=blocks,
        extra=1024,
        last_width=20,
        files=files,
        scope="research host with pixel and speech prefixes",
        size=dest.stat().st_size,
    )
    write(out / "experiment.json", summary)
    log("saved", summary["model"])


if __name__ == "__main__":
    cook(PARENT200, Path(sys.argv[1]), Path(sys.argv[2]))
