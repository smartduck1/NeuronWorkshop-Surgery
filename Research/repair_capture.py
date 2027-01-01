"""Cache exact last-block features for margin repair, keeping answer labels out of the forward pass."""

import torch
from deep_data import arguments, batches, digest_items, roster, text_for
from deep_fit import EDIT, install, save
from prospective import build, grid, load
from study import read, store
from verdict import check


@torch.no_grad()
def extract(m, c, data):
    proj = m.get_submodule(EDIT[-1][:-7])
    output = m.decoder.block[-1]
    features = []
    residual = []
    h = proj.register_forward_pre_hook(
        lambda _, args: features.append(args[0][:, 0].clone())
    )
    g = output.register_forward_hook(
        lambda _, args, result: residual.append(result[0][:, 0].clone())
    )
    try:
        scores = torch.cat(
            [
                m(
                    input_ids=ids,
                    attention_mask=mask,
                    decoder_input_ids=prefix,
                    use_cache=False,
                ).logits[:, 0, c]
                for ids, mask, prefix in data
            ]
        )
    finally:
        g.remove()
        h.remove()
    x = torch.cat(features)
    y = torch.cat(residual)
    head = m.lm_head.weight[c] * m.decoder.final_layer_norm.weight
    if m.config.scale_decoder_outputs:
        head = head * (m.model_dim**-0.5)
    scale = torch.rsqrt(
        y.square().mean(1) + m.decoder.final_layer_norm.variance_epsilon
    )
    z = (y @ head.T) * scale[:, None]
    check(torch.equal(scores.argmax(1), z.argmax(1)), "Modified output head")
    return {"x": x, "y": y, "z": scores, "head": head, "scale": scale}


def run(a):
    f = a.folder
    ds = roster(f)
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    p = f / "transform"
    for part in ("search", "replication", "blind", "reserve", "future"):
        if (p / f"features-{part}.json").exists():
            continue
        items = ds[part]
        h = extract(m, c, batches(tok, text_for(items), 32))
        if part in ("search", "replication"):
            check(
                h["z"].argmax(1).tolist()
                == read(p / f"{part}-forecast.json")["votes"]["mix17"],
                "Checkpoint drift",
            )
        rec = save(f, "cache/terminal-" + part, h)
        store(
            p / f"features-{part}.json", {"items": digest_items(items), "record": rec}
        )
        print(part, len(items), h["x"].shape, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
