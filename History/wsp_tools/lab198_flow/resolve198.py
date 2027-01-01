"""Refit confidence, seal weights, replay all controls and then test on a new sample."""

from contrast198 import *
from stress198 import check


@torch.no_grad()
def resolve(m, out):
    out.mkdir()
    c = bundle(m)
    model = read(FLOW / "calibration.json")
    need(model["input_hash"] == sha(FLOW / "comparison.json"), "different margins")
    vocab = torch.full((m.lm_head.weight.shape[0],), -1, dtype=torch.int16)
    for i, t in enumerate(NAMES):
        for name in (t, " " + t):
            ids = m.tokenizer.encode(name, add_special_tokens=False).ids
            if len(ids) == 1:
                vocab[ids[0]] = i
    need(len(vocab.unique()) == 7, "incomplete palette")
    c.install_confidence(
        torch.tensor(model["coefficients"], device="cuda"), vocab.cuda()
    )
    save_file(c.cpu().state_dict(), out / "weights.safetensors")
    c.cuda()
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            parent=m.digest,
            previous=sha(FLOW / "coupled/weights.safetensors"),
            code=sha(__file__),
            model=sha(FLOW / "model198.py"),
            calibration=sha(FLOW / "calibration.json"),
            new_trial=dict(seed=1427599, start=64, n=128),
        ),
    )
    log("locked")
    language(m, out)
    check(m, out / "separate")
    for name, start, seed in [("pose", 32, 887781), ("replication", 64, 1427599)]:
        fresh, _, ys = collection(m, 1, seed, start)
        need(len(ys) == 128, "incomplete split")
        result = []
        for q in extra()[1]:
            base = decode(m, question(m, q), fresh)
            result.append(
                dict(
                    task=1,
                    prompt=q,
                    original=base,
                    edited=base,
                    current=m.answer_event(q, fresh),
                    truth=ys,
                )
            )
        write(
            out / (name + ".json"),
            dict(rows=result, results=summarize(result), start=start, seed=seed),
        )
        log(name, summarize(result))


if __name__ == "__main__":
    resolve(load_flow(DORY), Path(sys.argv[1]))
