"""Precommit multiblock previews and compare against ordinary full passes through a second copy."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import torch
from deep_data import arguments, batches, digest_items, model, roster, text_for
from deep_fit import digest
from study import file_hash, store
from transformer_cascade import TransformerCascade


def groups(depth, gated):
    mid = depth // 2
    last = depth - 1
    wi = "wi_0" if gated else "wi"
    return {
        "early encoder": [
            "encoder.block.0.layer.0.SelfAttention.v.weight",
            f"encoder.block.{mid}.layer.1.DenseReluDense.wo.weight",
        ],
        "encoder and decoder": [
            f"encoder.block.{mid}.layer.0.SelfAttention.q.weight",
            "decoder.block.1.layer.1.EncDecAttention.k.weight",
            f"decoder.block.{last}.layer.2.DenseReluDense.wo.weight",
        ],
        "full decoder": [
            "decoder.block.0.layer.0.SelfAttention.v.weight",
            "decoder.block.1.layer.1.EncDecAttention.q.weight",
            f"decoder.block.{mid}.layer.2.DenseReluDense.{wi}.weight",
        ],
        "cross attention": [
            f"decoder.block.{mid}.layer.1.EncDecAttention.{k}.weight"
            for k in ("k", "v", "o")
        ],
        "joint late": [
            f"decoder.block.{last - 2}.layer.0.SelfAttention.q.weight",
            f"decoder.block.{last - 1}.layer.2.DenseReluDense.{wi}.weight",
            f"decoder.block.{last}.layer.2.DenseReluDense.wo.weight",
        ],
        "last block": [f"decoder.block.{last}.layer.2.DenseReluDense.wo.weight"],
    }


def patch(params, paths, strength, seed):
    g = torch.Generator().manual_seed(seed)
    d = {}
    for path in paths:
        w = params[path]
        d[path] = torch.randn(w.shape, generator=g) * strength * w.std()
    return d


def timeit(func):
    start = perf_counter()
    v = func()
    return v, (perf_counter() - start) * 1000


def test(a, kind, items):
    tok, m, _ = model(a.t5 if kind == "small" else a.flan)
    check = deepcopy(m).eval()
    ids, mask, _ = next(batches(tok, text_for(items), len(items)))
    prefix = (
        torch.tensor(
            [[0, *tok("The main topic is", add_special_tokens=False).input_ids]]
        )
        .expand(len(items), -1)
        .contiguous()
    )

    def full(net):
        return net(
            input_ids=ids,
            attention_mask=mask,
            decoder_input_ids=prefix,
            use_cache=False,
        ).logits

    ref = full(m)
    cap, cost = timeit(lambda: TransformerCascade(m, ids, mask, prefix))
    if not torch.allclose(ref, cap.before, atol=1e-4, rtol=1e-5):
        raise ValueError("Inconsistent reference")
    params = dict(m.named_parameters())
    targets = dict(check.named_parameters())
    depth = len(m.decoder.block)
    proposals = []
    predictions = []
    for j, (tag, paths) in enumerate(groups(depth, kind == "flan").items()):
        for strength in (0.2, 0.7):
            seed = 7282 + 2 * j + int(strength > 0.5)
            d = patch(params, paths, strength, seed)
            trace = []
            out = cap.preview(d, trace)
            votes = out.argmax(2)
            predictions.append(out)
            proposals.append(
                {
                    "kind": tag,
                    "paths": paths,
                    "strength": strength,
                    "seed": seed,
                    "pre": digest(votes),
                    "cascade": trace,
                    "switched": int((votes != ref.argmax(2)).sum()),
                }
            )
    lock = a.folder / f"transform/{kind}-before.json"
    store(
        lock,
        {
            "model": kind,
            "depth": depth,
            "heads": m.config.num_heads,
            "tokens": prefix.numel(),
            "prefix": prefix[0].tolist(),
            "vocab": ref.size(-1),
            "input": digest_items(items),
            "edits": proposals,
        },
    )
    results = []
    for item, preview in zip(proposals, predictions, strict=True):
        d = patch(params, item["paths"], item["strength"], item["seed"])
        for key, t in d.items():
            targets[key].copy_(params[key] + t)
        actual = full(check)
        timing = []
        fulltime = []
        for i in range(3):
            for choice in [0, 1] if i % 2 == 0 else [1, 0]:
                if choice == 0:
                    _, ms = timeit(lambda d=d: cap.preview(d))
                    timing.append(ms)
                else:
                    _, ms = timeit(lambda: full(check))
                    fulltime.append(ms)
        for key in d:
            targets[key].copy_(params[key])
        results.append(
            {
                "post": digest(actual.argmax(2)),
                "mismatches": int((preview.argmax(2) != actual.argmax(2)).sum()),
                "maxerr": float((actual - preview).abs().max()),
                "full": fulltime,
                "cached": timing,
            }
        )
        print(
            kind,
            item["kind"],
            item["strength"],
            results[-1]["mismatches"],
            results[-1]["maxerr"],
            round(median(fulltime) / median(timing), 2),
            flush=True,
        )
    if not torch.equal(full(m), ref):
        raise RuntimeError("Source model changed")
    store(
        a.folder / f"transform/{kind}-after.json",
        {"lock": file_hash(lock), "records": results, "cache_ms": cost},
    )


def run(a):
    items = roster(a.folder)["reference"][:16]
    for kind in ("small", "flan"):
        if not (a.folder / f"transform/{kind}-after.json").exists():
            test(a, kind, items)


if __name__ == "__main__":
    run(arguments(__doc__))
