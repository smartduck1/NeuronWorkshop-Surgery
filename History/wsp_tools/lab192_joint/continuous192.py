"""Route a digit image or a short spoken digit to waveform samples through a continuous mixture of Dory token embeddings."""

from joint192 import *
from states192 import states
from render192 import Tied, condition, synth
from melded import digit_ids, wiring
from native import observe
import torch.nn.functional as F


def sense(m, kind, raw):
    need(
        raw.ndim == 2 and raw.shape[1] == 2254 and len(raw) == len(kind), "input width"
    )
    spec = np.zeros((len(kind), 4), np.int64)
    spec[:, 0] = kind
    need(np.isin(kind, [0, 1]).all(), "recognition modes only")
    ids = digit_ids(m.tokenizer)
    emb = wiring(m, m.tokenizer, spec, raw)
    first = []
    last = []
    for batch in emb.split(64):
        z = observe(m, batch, 0)
        first.append(z["signal"][:, 1, :10].float())
        last.append(m.lm_head(z["residual"][:, 1])[:, ids].float())
    return torch.cat(first), torch.cat(last)


def combine(early, late, a, b):
    need(
        early.shape == late.shape
        and early.shape[1] == 10
        and torch.isfinite(early).all()
        and torch.isfinite(late).all(),
        "nonfinite readout",
    )
    need(0 < a <= 128 and 0 <= b <= 4, "gain")
    return F.softmax(a * early + b * late, dim=-1)


def reveal(m, dist, weights, contextual=True):
    need(
        dist.ndim == 2
        and dist.shape[1] == 10
        and torch.isfinite(dist).all()
        and dist.min() >= 0
        and torch.allclose(dist.sum(-1), torch.ones_like(dist[:, 0]), atol=1e-5),
        "probability simplex",
    )
    w = m.model.embed_tokens.weight
    prefix = "<en>The number is " if contextual else "<en>"
    tokens = torch.tensor(char_ids(m.tokenizer, prefix + "0.</en>"), device=w.device)
    seq = w[tokens].expand(len(dist), -1, -1).clone()
    # No hard token, label, word or decoded string is selected. The digit position is a continuous residual vector.
    seq[:, len(prefix)] = (dist @ w[digit_ids(m.tokenizer)].float()).to(w.dtype)
    parts = states(m, embeds=seq)
    return condition(parts, weights, "fitted")


def choose(early, late, truth):
    ranks = []
    for a in (6, 12, 24, 48, 72, 96, 128):
        for b in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
            z = a * early + b * late
            ranks.append(
                dict(
                    a=a,
                    b=b,
                    nll=float(F.cross_entropy(z, truth)),
                    correct=int((z.argmax(1) == truth).sum()),
                )
            )
    return min(ranks, key=lambda r: (-r["correct"], r["nll"])), ranks


def direct(m, kind, raw, gains, voice, seed, steps=6):
    x, z = sense(m, [kind], raw)
    p = combine(x, z, gains["a"], gains["b"])
    need(float(p.max()) > 0.7, "ambiguous digit")
    w = m.weights()
    c = reveal(m, p, w)
    return synth(m.plan, w, c, voice=voice, seed=seed, steps=steps, shared=Tied(m))


@torch.inference_mode()
def panel(folder, bank, out, contextual=True):
    out.mkdir()
    m = load_joint(folder)
    w = m.weights()
    d = np.load(bank)
    j = (d["spec"][:, 0] < 2) & (d["spec"][:, 1] > 0)
    kind, part, y, _ = d["spec"][j].T
    raw = d["data"][j]
    x, z = sense(m, kind, raw)
    val = part == 1
    test = part == 2
    target = torch.tensor(y, device="cuda")
    params, experiments = choose(x[val], z[val], target[val])
    print("chosen by validation", params, flush=True)
    write(
        out / "gains.json",
        dict(model=m.digest, selected=params, comparisons=experiments),
    )
    probs = combine(x[test], z[test], params["a"], params["b"])
    marks = {}
    for name, logits in [
        ("early", x[test]),
        ("late_digit_only", z[test]),
        ("joint", probs),
    ]:
        marks[name] = [
            int(
                (
                    (logits.argmax(-1) == target[test])
                    & torch.tensor(kind[test] == k, device="cuda")
                ).sum()
            )
            for k in (0, 1)
        ]
    write(out / "scores.json", marks)
    print("reserved", marks, flush=True)
    # Testing always emits an audio file for every item, even for weak probabilities.
    conditioning = torch.cat([reveal(m, p, w, contextual) for p in probs.split(32)])
    rows = []
    for i, (tag, label) in enumerate(zip(kind[test], y[test])):
        joint = Tied(m)
        fn = f"clip-{i:03}.wav"
        item = dict(
            i=i,
            mode=["image", "sound"][tag],
            confidence=float(probs[i].max()),
            top=int(probs[i].argmax()),
            text=("The number is " if contextual else "") + str(label),
        )
        try:
            wave, metrics = synth(
                m.plan,
                w,
                conditioning[i : i + 1],
                seed=3210 + i,
                voice=0,
                steps=6,
                shared=joint,
            )
            save_audio(out / fn, wave)
            item.update(file=fn, **metrics)
        except ValueError as exc:
            item["error"] = str(exc)
        rows.append(item)
        if (i + 1) % 30 == 0:
            print(i + 1, "/", len(probs), flush=True)
    write(out / "panel.json", rows)


if __name__ == "__main__":
    panel(
        *(Path(x) for x in sys.argv[1:4]), contextual="--isolated" not in sys.argv[4:]
    )
