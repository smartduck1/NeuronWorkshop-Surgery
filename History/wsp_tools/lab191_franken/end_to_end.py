"""Check full-vocabulary predictions and free numeric completions. The edited copy is truncated in RAM for each control."""

from melded import *
from media import generate, panel
import sys
import torch.nn.functional as F


def probes():
    pairs = []
    for a, b in [
        (9, 8),
        (3, 6),
        (4, 7),
        (6, 5),
        (2, 8),
        (10, 3),
        (11, 4),
        (13, 8),
        (7, 5),
        (8, 2),
        (4, 2),
        (6, 7),
    ]:
        pairs.extend(
            [
                (f"{a} * {b} = ", str(a * b)),
                (f"{a} + {b} = ", str(a + b)),
                (f">>> sum(range({a}))\n", str(sum(range(a)))),
                (f">>> ({a} ** 2) % {b}\n", str(a**2 % b)),
                (f'>>> len("x" * {a})\n', str(a)),
                (f">>> sorted([{a}, {b}])[0]\n", str(min(a, b))),
            ]
        )
    return pairs + [
        (
            (
                ">>> len([1,2])\n2\n>>> sum([3,4])\n7\n"
                if q.startswith(">>>")
                else "3 + 4 = 7\n2 * 4 = 8\n"
            )
            + q,
            a,
        )
        for q, a in pairs
    ]


def free(model, tok, reverse=False):
    pairs = probes()
    data = {}
    for i, (q, g) in enumerate(pairs):
        p = tok.encode(q, add_special_tokens=False).ids
        data.setdefault(len(p), []).append((i, p))
    pred = [None] * len(pairs)
    for group in data.values():
        if reverse:
            group = group[::-1]
        inp = torch.tensor([z for _, z in group], device="cuda")
        for _ in range(3):
            x = model.model(input_ids=inp, use_cache=False).last_hidden_state[:, -1]
            inp = torch.cat([inp, model.lm_head(x).argmax(-1, keepdim=True)], 1)
        for (i, _), seq in zip(group, inp[:, -3:].tolist()):
            pred[i] = tok.decode(seq)
    return pred


def text_states(model):
    path = Path.home() / "NeuronWorkshop/texts/eval_en.i32"
    tokens = torch.tensor(
        np.fromfile(path, dtype="<i4", count=4096, offset=100000).astype("int64"),
        device="cuda",
    ).view(-1, 64)
    y = torch.cat(
        [
            model.model(input_ids=z, use_cache=False).last_hidden_state[:, :-1]
            for z in tokens.split(8)
        ]
    )
    return y.flatten(0, 1), tokens[:, 1:].flatten()


def text_compare(model, orig, edited, truth):
    delta = []
    left = []
    right = []
    diff = []
    for x, y, t in zip(orig.split(40), edited.split(40), truth.split(40)):
        a, b = [F.log_softmax(model.lm_head(z).float(), -1) for z in (x, y)]
        left.append(a.argmax(1))
        right.append(b.argmax(1))
        delta.append((a.exp() * (a - b)).sum(1))
        diff.append((a - b).gather(1, t[:, None]))
    x, y, kl, diff = map(torch.cat, [left, right, delta, diff])
    return dict(
        n=len(x),
        losses=torch.where((x == truth) & (y != truth))[0].tolist(),
        gains=torch.where((x != truth) & (y == truth))[0].tolist(),
        flips=int((x != y).sum()),
        max_kl=float(kl.max()),
        mean_kl=float(kl.mean()),
        nll_change=float(diff.mean()),
    )


def language_answer(model, tok, emb):
    out = []
    for z in emb.split(64):
        r = model.model(inputs_embeds=z, use_cache=False).last_hidden_state[:, -1]
        out += model.lm_head(r).argmax(1).tolist()
    ids = digit_ids(tok)
    return np.array([ids.index(i) if i in ids else -1 for i in out])


@torch.inference_mode()
def main(root, folder, out, mode="quiet"):
    require(not out.exists(), "choose new report")
    require(str(mode) in ("dense", "quiet"), "expected dense or quiet")
    model, tok = load(folder, stable=str(mode) == "quiet")
    d = np.load(root / "bank.npz")
    mask = (d["spec"][:, 1] == 2) & (d["spec"][:, 0] < 2)
    spec = d["spec"][mask]
    m, s, y, k = spec.T
    emb = wiring(model, tok, spec, d["data"][mask])
    results = dict(model=sha(folder / "experiment.json"), mode=str(mode))
    pics, voices = generate(model, tok, "0123456789", 3)
    results["self"] = []
    for j, x in enumerate([pics, voices]):
        response = language_answer(
            model, tok, wiring(model, tok, [[j, 0, 0, 0]] * len(x), panel(j, x))
        )
        results["self"].append(response.tolist())
    states = {}
    for label in ["both", "first", "original"]:
        if label == "first":
            unextend(model, -1)
        if label == "original":
            unextend(model, 0)
        ans = language_answer(model, tok, emb)
        repeat = language_answer(model, tok, emb.flip(0))[::-1]
        results[label] = dict(
            predictions=ans.tolist(),
            correct=[int((ans[m == j] == y[m == j]).sum()) for j in (0, 1)],
            repeat=int((ans == repeat).sum()),
        )
        states[label], truth = text_states(model)
        print(label, results[label]["correct"], results[label]["repeat"], flush=True)
        if label != "first":
            results[label]["free"] = free(model, tok)
            results[label]["repeat_free"] = free(model, tok, True)
    for label, left, right in [
        ("combined", "original", "both"),
        ("last_only", "first", "both"),
    ]:
        results[label] = text_compare(model, states[left], states[right], truth)
        print(label, results[label], flush=True)

    def score(answers):
        return [
            bool(re.match(r"^\s*(?:#\s*)?" + g + r"(?!\d|\.\d)", answer))
            for answer, (_, g) in zip(answers, probes())
        ]

    for key in ["free", "repeat_free"]:
        a = score(results["original"][key])
        b = score(results["both"][key])
        results[key] = dict(
            n=len(a),
            base=sum(a),
            edited=sum(b),
            lost=[i for i, (x, y) in enumerate(zip(a, b)) if x and not y],
            gained=[i for i, (x, y) in enumerate(zip(a, b)) if y and not x],
        )
        print(key, results[key], flush=True)
    results["truth"] = probes()
    results["agree_free"] = sum(
        a == b for a, b in zip(results["both"]["free"], results["both"]["repeat_free"])
    )
    print("self", results["self"], flush=True)
    with out.open("x", encoding="utf-8") as h:
        json.dump(results, h, allow_nan=False, indent=1)


if __name__ == "__main__":
    main(*(Path(k) for k in sys.argv[1:]))
