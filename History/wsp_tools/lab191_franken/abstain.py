"""Optional conservative classification by independent full-vocabulary agreement and a validation-set margin."""

import sys, json, numpy as np
from pathlib import Path


def decide(policy, parent, kind, logits, vocab):
    v = np.asarray(logits)
    if policy["model"] != parent or policy["quantile"] != 0.1:
        raise ValueError("wrong calibration")
    t = policy["minimum"][kind]
    if v.shape != (10,) or not np.isfinite(v).all() or not np.isfinite(t) or t < 0:
        raise ValueError("invalid scores")
    a = np.sort(v)
    return int(vocab) if vocab == v.argmax() and a[-1] - a[-2] >= t else None


def calibrate(root, folder, stress, out):
    from melded import load, wiring, signal, require
    from end_to_end import language_answer
    from teacher import glyph, features

    require(not out.exists(), "use a fresh evidence file")
    m, tok = load(folder)
    parent = json.loads((folder / "experiment.json").read_bytes())["model"]
    d = np.load(root / "bank.npz")
    a = np.load(stress)

    def run(mode, x):
        spec = np.zeros((len(mode), 4), np.int64)
        spec[:, 0] = mode
        logits = signal(m, tok, spec, x)[:, :10].cpu().numpy()
        words = language_answer(m, tok, wiring(m, tok, spec, x))
        return logits, words

    mode, s, y, _ = d["spec"].T
    val = (mode < 2) & (s == 1)
    v, _ = run(mode[val], d["data"][val])
    gaps = np.diff(np.sort(v)[:, -2:], axis=1)[:, 0]
    minimum = [
        float(np.quantile(gaps[(mode[val] == j) & (v.argmax(1) == y[val])], 0.1))
        for j in range(2)
    ]
    policy = dict(model=parent, minimum=minimum, quantile=0.1, panels={})

    def report(name, modes, truth, x):
        logits, words = run(modes, x)
        guarded = np.array(
            [
                decide(policy, parent, j, row, w)
                for j, row, w in zip(modes, logits, words)
            ]
        )
        consensus = logits.argmax(1) == words
        offered = guarded != None
        good = words == truth
        r = dict(
            n=len(modes),
            agreements=int(consensus.sum()),
            prior_correct=int((consensus & good).sum()),
            answers=int(offered.sum()),
            correct=int((offered & good).sum()),
            errors=int((offered & ~good).sum()),
        )
        policy["panels"][name] = r
        print(name, r, flush=True)

    for j in range(2):
        ix = (s == 2) & (mode == j)
        report(["reserve-image", "reserve-audio"][j], mode[ix], y[ix], d["data"][ix])
    tag, y, k = a["meta"].T
    for name, ix in [
        ("stress-image", (tag == 0) & (y >= 0)),
        ("stress-audio", (tag == 1) & (y >= 0)),
        ("letters", (tag == 0) & (y < 0)),
        ("noise", (tag == 1) & (y < 0)),
    ]:
        report(name, tag[ix], y[ix], a["data"][ix])
    rng = np.random.default_rng(511637)
    z = np.zeros((26, 2254), np.float32)
    for i, letter in enumerate("abcdefghijklmnopqrstuvwxyz"):
        z[i, :256] = glyph(letter, "sylfaen", angle=8).flatten()
    report("new-lowercase", np.zeros(26, int), -np.ones(26), z)
    sounds = np.stack(
        [
            features(
                rng.normal(0, 0.1, 6144).cumsum().astype("float32") * 0.04
            ).flatten()
            for j in range(30)
        ]
    )
    report("new-colored-noise", np.ones(30, int), -np.ones(30), sounds)
    with out.open("x") as f:
        json.dump(policy, f, indent=1)


if __name__ == "__main__":
    calibrate(*(Path(x) for x in sys.argv[1:]))
