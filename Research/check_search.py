"""Independently execute every precommitted intervention on a disposable model, then grade all outcomes."""

import torch
from deep_data import arguments, batches, digest_items, roster, rows, text_for
from deep_fit import EDIT, digest
from edit_planner import plan
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def run(a):
    f = a.folder
    p = f / "transform"
    rec = read(p / "search-forecast.json")
    config = read(p / "search-policy.json")
    cases = roster(f)["search"]
    seal = file_hash(p / "search-forecast.json")
    check(
        rec["lock"] == file_hash(p / "search-policy.json")
        and config["items"] == digest_items(cases)
        and config["plans"] == grid(),
        "Search configuration changed",
    )
    print("Checking seal", seal, flush=True)
    tok, m, c, d = load(a)
    inputs = list(batches(tok, text_for(cases), 64))
    enc = [
        m.encoder(input_ids=ids, attention_mask=mask, use_cache=False)
        for ids, mask, _ in inputs
    ]
    params = dict(m.named_parameters())
    anchor = {k: params[k].clone() for k in EDIT}
    results = {}
    for i, (k, row) in enumerate(grid().items()):
        for key, x in build(d, row).items():
            params[key].copy_(anchor[key] + x)
        selected = k in rec["choices"].values() or k in ("mask00", "mask31")
        z = torch.cat(
            [
                m(
                    **({"input_ids": ids} if selected else {"encoder_outputs": h}),
                    attention_mask=mask,
                    decoder_input_ids=prefix,
                    use_cache=False,
                ).logits[:, 0, c]
                for (ids, mask, prefix), h in zip(inputs, enc, strict=True)
            ]
        )
        for key, original in anchor.items():
            params[key].copy_(original)
        vote = z.argmax(1)
        check(
            bool(torch.isfinite(z).all()) and vote.tolist() == rec["votes"][k],
            "Prediction mismatch at " + k,
        )
        results[k] = {"votes": digest(vote), "full": selected}
        if i % 8 == 0:
            print("Validated", i + 1, flush=True)
    store(p / "search-actual.json", {"lock": seal, "results": results})
    labels = {i: int(y) - 1 for i, _, y in rows(f, "test")}
    truth = [labels[i] for i, _ in cases]
    realized = plan(rec["votes"], [[int(j == y) for j in range(4)] for y in truth])
    store(
        p / "search-scored.json",
        {"lock": file_hash(p / "search-actual.json"), "truth": truth, **realized},
    )
    print("Predicted vs best in hindsight", rec["choices"], realized["choices"])
    for k in dict.fromkeys(
        ["mask31", *rec["choices"].values(), *realized["choices"].values()]
    ):
        print(k, realized["scores"][k], flush=True)
    print("Block effects", realized["effects"])


if __name__ == "__main__":
    run(arguments(__doc__))
