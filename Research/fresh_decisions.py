"""Lock predicted choices and risk distributions on titles excluded from every fitted component of this trial."""

from copy import deepcopy

import torch
from challenge_alarm import heldout
from conserved import distribution
from deep_data import arguments, batches, digest_items, roster, text_for, train_y
from deep_fit import EDIT, install, restore_delta
from depth_probes import apply, views
from prospective import build, grid, load
from study import file_hash, read, store
from transformer_cascade import TransformerCascade
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    cfg = read(p / "alarm-plan.json")
    sample = heldout(roster(f))
    check(cfg["novel"] == digest_items(sample), "Unexpected panel")
    tok, m, c, d = load(a)
    start = read(p / "search-policy.json")
    w = restore_delta(f, start["weights"])
    weights = {
        k: restore_delta(f, read(p / f"{k}-policy.json")["weights"])
        for k in ("guard", "expanded")
    }
    base = build(d, grid()["mix17"])
    changes = {"parent": {}, "original": build(d, grid()["mask31"]), "cautious": base}
    for k, v in weights.items():
        changes[k] = {**base, EDIT[-1]: base[EDIT[-1]] + v[EDIT[-1]]}
    X = list(batches(tok, text_for(sample), 32))
    dest = p / "novel-preview.json"
    if not dest.exists():
        votes = {k: [] for k in changes}
        posterior = []
        for i, b in enumerate(X):
            cap = TransformerCascade(m, *b, c)
            posterior.extend(
                distribution(apply(views(cap, b[1]), w), start["internal"]).tolist()
            )
            for k, v in changes.items():
                votes[k].extend(cap.preview(v)[:, 0].argmax(1).tolist())
            if i % 16 == 0:
                print("Forecast", i * 32, flush=True)
        store(
            dest,
            {
                "lock": file_hash(p / "expanded-policy.json"),
                "risk": file_hash(p / "alarm-scores.json"),
                "items": cfg["novel"],
                "votes": votes,
                "belief": posterior,
            },
        )
    pre = read(dest)
    check(pre["items"] == cfg["novel"], "Stale predictions")
    enc = [
        m.encoder(input_ids=ids, attention_mask=mask, use_cache=False)
        for ids, mask, _ in X
    ]
    verified = {}
    for k, v in changes.items():
        test = deepcopy(m)
        if k in weights:
            install(test, base)
            install(test, weights[k])
        else:
            install(test, v)
        z = torch.cat(
            [
                test(
                    encoder_outputs=h,
                    attention_mask=mask,
                    decoder_input_ids=prefix,
                    use_cache=False,
                ).logits[:, 0, c]
                for h, (_, mask, prefix) in zip(enc, X, strict=True)
            ]
        )
        check(
            torch.isfinite(z).all() and z.argmax(1).tolist() == pre["votes"][k],
            "Full decoder disagreement",
        )
        verified[k] = z.argmax(1).tolist()
        del test
        print("Verified", k, flush=True)
    truth = train_y(f, sample).tolist()
    store(
        p / "novel-scored.json",
        {"lock": file_hash(dest), "actual": verified, "truth": truth},
    )
    for k, v in verified.items():
        base = verified["cautious"]
        print(
            k,
            sum(t == b for b, t in zip(v, truth, strict=True)),
            sum(b == t != u for u, b, t in zip(base, v, truth, strict=True)),
            sum(b != t == u for u, b, t in zip(base, v, truth, strict=True)),
        )


if __name__ == "__main__":
    run(arguments(__doc__))
