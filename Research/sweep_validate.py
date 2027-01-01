"""Verify every additional headline proposal through the stock decoder. Its encoder is unedited."""

import torch
from deep_data import arguments, batches, model, roster, text_for
from deep_fit import digest, install, restore_delta
from deep_predict import edits
from study import file_hash, read, store


def run(a):
    f = a.folder
    fit = read(f / "transform/fit.json")
    tok, m, c = model(a.t5)
    install(m, restore_delta(f, fit["parent"]["weights"]))
    patches = edits(restore_delta(f, fit["change"]["weights"]))
    params = dict(m.named_parameters())
    base = {k: params[k].clone() for k in patches["full"]}
    parts = roster(f)
    for key in ("blind", "reserve", "future"):
        if (f / f"transform/{key}-sweep.json").exists():
            continue
        data = list(batches(tok, text_for(parts[key])))
        path = f / f"transform/{key}-preview.json"
        pre = read(path)
        enc = [
            m.encoder(input_ids=ids, attention_mask=mask, use_cache=False)
            for ids, mask, _ in data
        ]
        results = {}
        for name, patch in patches.items():
            for k, delta in patch.items():
                params[k].copy_(base[k] + delta)
            actual = torch.cat(
                [
                    m(
                        encoder_outputs=h,
                        attention_mask=mask,
                        decoder_input_ids=prefix,
                        use_cache=False,
                    ).logits[:, 0, c]
                    for h, (_, mask, prefix) in zip(enc, data, strict=True)
                ]
            )
            for k in patch:
                params[k].copy_(base[k])
            expected = torch.tensor(pre["scores"][name])
            mismatches = int((actual.argmax(1) != expected.argmax(1)).sum())
            print(key, name, mismatches, flush=True)
            if mismatches:
                raise ValueError("Sweep mismatch")
            results[name] = {
                "votes": digest(actual.argmax(1)),
                "maxerr": float((expected - actual).abs().max()),
                "mismatch": mismatches,
            }
        store(
            f / f"transform/{key}-sweep.json",
            {"lock": file_hash(path), "results": results},
        )


if __name__ == "__main__":
    run(arguments(__doc__))
