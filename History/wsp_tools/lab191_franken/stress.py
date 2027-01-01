"""Blind recognition under stronger perturbations. Separately measure false accepts on letters and noise."""

from end_to_end import *


@torch.inference_mode()
def assess(folder, file, out):
    require(not out.exists(), "choose a fresh report")
    model, tok = load(folder)
    data = np.load(file)
    mode, y, group = data["meta"].T
    spec = np.zeros((len(mode), 4), np.int64)
    spec[:, 0] = mode
    logits = signal(model, tok, spec, data["data"])[:, :10]
    pred = logits.argmax(1).cpu().numpy()
    embedded = wiring(model, tok, spec, data["data"])
    words = language_answer(model, tok, embedded)
    evidence = pred == words
    result = dict(
        parent=json.loads((folder / "experiment.json").read_bytes())["model"],
        rows=[],
        metrics={},
    )
    for j in range(len(y)):
        result["rows"].append(
            list(map(int, (mode[j], y[j], group[j], pred[j], words[j])))
        )
    for key, ix in [
        ("font", (y >= 0) & (mode == 0)),
        ("audio", (y >= 0) & (mode == 1) & (group < 2)),
        ("noisy", (y >= 0) & (mode == 1) & (group >= 2)),
        ("letters", (y < 0) & (mode == 0)),
        ("noise", (y < 0) & (mode == 1)),
    ]:
        r = dict(n=int(ix.sum()), agreed=int(evidence[ix].sum()))
        if (y[ix] >= 0).all():
            r.update(
                internal=int((pred[ix] == y[ix]).sum()),
                vocab=int((words[ix] == y[ix]).sum()),
                agreed_correct=int(((y == words) & ix & evidence).sum()),
            )
        result["metrics"][key] = r
        print(key, r, flush=True)
    with out.open("x") as h:
        json.dump(result, h, indent=1)


if __name__ == "__main__":
    assess(*(Path(x) for x in sys.argv[1:]))
