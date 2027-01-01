"""Cache the inputs immediately before the final feed-forward gate for coupled matrix repair."""

import torch
from deep_data import arguments, batches, digest_items, roster, text_for
from deep_fit import install, save
from prospective import build, grid, load
from study import store
from verdict import check


def blocks(f):
    ds = roster(f)
    return {
        **{k: ds[k] for k in ("search", "replication", "blind", "reserve", "future")},
        "novel": ds["reference"][32000:34048],
        "practice": ds["reference"][36000:39072],
        "reserve2": ds["reference"][42000:44048],
    }


def run(a,panels=None):
    f = a.folder
    p = f / "transform"
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    mod = m.decoder.block[-1].layer[-1]
    ff = mod.DenseReluDense
    head = m.lm_head.weight[c] * m.decoder.final_layer_norm.weight * (m.model_dim**-0.5)
    matrices = save(
        f,
        "cache/joint-model",
        {
            "head": head,
            "wi": ff.wi.weight,
            "wo": ff.wo.weight,
            "norm": m.decoder.final_layer_norm.weight,
        },
    )
    for k, items in (blocks(f) if panels is None else panels).items():
        path = p / f"joint-input-{k}.json"
        if path.exists():
            continue
        h = []
        x = []

        def collect_start(module, args, h=h):
            h.append(args[0][:, 0].clone())

        def collect_input(module, args, x=x):
            x.append(args[0][:, 0].clone())

        h1 = mod.register_forward_pre_hook(collect_start)
        h2 = ff.wi.register_forward_pre_hook(collect_input)
        try:
            outputs = []
            for ids, mask, pref in batches(tok, text_for(items), 48):
                enc = m.encoder(input_ids=ids, attention_mask=mask, use_cache=False)
                out = m.decoder(
                    input_ids=pref,
                    encoder_hidden_states=enc.last_hidden_state,
                    encoder_attention_mask=mask,
                    use_cache=False,
                )
                outputs.append(
                    (out.last_hidden_state[:, 0] @ m.lm_head.weight[c].T)
                    * (m.model_dim**-0.5)
                )
        finally:
            h1.remove()
            h2.remove()
        z = torch.cat(outputs)
        x = torch.cat(x)
        h = torch.cat(h)
        last = h + torch.relu(x @ ff.wi.weight.T) @ ff.wo.weight.T
        check(
            torch.equal((last @ head.T).argmax(1), z.argmax(1)), "Reduced head mismatch"
        )
        inputs = save(
            f,
            "cache/joint-" + k,
            {
                "x": x,
                "h": h,
                "scale": torch.rsqrt(last.square().mean(1) + 1e-6),
                "votes": z.argmax(1),
            },
        )
        store(path, {"record": inputs, "model": matrices, "items": digest_items(items)})
        print("Captured", k, len(x), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
