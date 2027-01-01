"""Replay both historical checkpoints on the new headlines, without collecting labels."""

import torch
from deep_data import arguments, batches, digest_items, real, text_for
from deep_fit import install
from pair_inputs import panels
from pair_trace import patch
from pair_transfer import eligible
from prospective import build, grid, load
from study import store
from verdict import check


def test_panels(f):
    return {"pblind": panels(f)["pblind"], "publisher": eligible(f)}


def stock(tok, m, c, items, size=39):
    z = torch.cat([real(m, *b, c) for b in batches(tok, text_for(items), size)])
    check(bool(z.isfinite().all()), "Nonfinite logits")
    return z.argmax(1).tolist()


def run(a):
    f = a.folder
    ds = test_panels(f)
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    for setting in ("cautious", "joint"):
        if setting == "joint":
            install(m, patch(f))
        for k, items in ds.items():
            path = f / f"transform/pair-base-{setting}-{k}.json"
            if path.exists():
                continue
            store(
                path, {"items": digest_items(items), "votes": stock(tok, m, c, items)}
            )
            print("Full model", setting, k, len(items), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
