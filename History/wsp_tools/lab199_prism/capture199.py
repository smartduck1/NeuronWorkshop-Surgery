from base199 import *
from load198 import *
from time198 import pooled
from prompts199 import *
from safetensors.torch import save_file
from language195 import represent
from inner195 import Inner


@torch.no_grad()
def obtain(m, rows):
    seq = [m.tokenizer.encode(q, add_special_tokens=False).ids for q in rows]
    values = []
    for i in range(0, len(seq), 8):
        part = seq[i : i + 8]
        n = max(map(len, part))
        seen = []

        def tap(mod, args, kwargs):
            seen.append(args[0])

        hook = m.model.layers[34].register_forward_pre_hook(tap, with_kwargs=True)
        try:
            m.model(
                input_ids=torch.tensor(
                    [x + [11] * (n - len(x)) for x in part], device="cuda"
                ),
                use_cache=False,
            )
        finally:
            hook.remove()
        for j, x in enumerate(part):
            values.append(pooled(seen[0][j : j + 1, : len(x)]))
    return torch.cat(values)


@torch.no_grad()
def run(out):
    out.mkdir()
    m = load_flow(DORY)
    need(m.digest == read(DORY / "experiment.json")["model"], "wrong parent")
    from phrases198 import novel

    train = binding()
    test = [(q, i) for i, qs in enumerate(blind_binding()) for q in qs]
    roles = [(q, i) for i, qs in enumerate(novel()) for q in qs]
    need(not set(q for q, i in train) & set(q for q, i in test), "phrase overlap")
    x = obtain(m, [q for q, i in train + test + roles])
    log("captured", x.shape)
    text, labels = zip(*styles())
    st = represent(m, text)
    cross = Inner.cross(m.model.layers[19].mlp, st[:, 2560:5120])
    save_file(
        dict(queries=x.cpu(), styles=st.cpu(), cross=cross.cpu()),
        out / "features.safetensors",
    )
    write(
        out / "language.json",
        dict(
            train=train,
            reserved=test,
            roles=roles,
            styles=text,
            labels=labels,
            sha=sha(out / "features.safetensors"),
        ),
    )
    log("done", len(text))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
