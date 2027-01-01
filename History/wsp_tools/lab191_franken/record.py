"""Freeze the host up to the editable MLP. The token stream and media use the same forward pass."""

from native import open_model, observe, digit_ids, torch, np, Path, sys
from safetensors.torch import save_file
import torch.nn.functional as F


def normal(x):
    return F.normalize(x.float(), dim=-1)


def inputs(spec, raw, digits):
    # Fixed wiring. No learned front end, feature extractor, target lookup or external decoder.
    device = digits.device
    spec = torch.as_tensor(spec, device=device)
    raw = torch.as_tensor(raw, device=device, dtype=torch.float32)
    mode, split, label, frame = spec.T
    x = torch.zeros(len(spec), 2560, device=device)
    for tag in (0, 1):
        ix = mode == tag
        n = 256 if tag == 0 else 2254
        u = raw[ix, :n]
        if tag == 1:
            u = u.view(-1, 14, 161)
            u = u - 0.55 * u.mean(1, keepdim=True)
            u = u.flatten(1)
        x[ix, :n] = normal(u - u.mean(1, keepdim=True))
    for tag in (2, 3):
        ix = mode == tag
        x[ix] = normal(digits[label[ix]])
    x[mode == 2, 2440] += frame[mode == 2].float() / 40
    ix = mode == 3
    x[ix, 2450 + frame[ix]] += 0.85
    x[torch.arange(len(x)), 2510 + mode] += 0.48
    return normal(x).half()


def questions():
    anchor = [
        "In the " + x + " we found the following " + y + "."
        for x in [
            "morning",
            "office",
            "garden",
            "evening",
            "afternoon",
            "archive",
            "shop",
            "market",
            "house",
        ]
        for y in ["evidence", "answer", "note"]
    ]
    anchor += [
        "Example " + str(i) + ": " + s
        for i, s in enumerate(
            [
                "3 + 4 = 7",
                "def g(x): return x - 2",
                "Answer in Spanish.",
                "Today it is raining.",
                "Si, el gato duerme.",
                "The opposite of high is low.",
                "Write a short summary.",
                "A square has four equal sides.",
                "The set contains 8 objects.",
                "x = 2 ** 3",
                "Sunrise is in the east.",
                "What is an algorithm?",
                "Send the translated phrase.",
                "Add 2 to 11.",
                "class M(object): pass",
                "Thank you very much.",
            ]
        )
    ]
    probes = []
    for a, b in [
        (2, 3),
        (7, 1),
        (8, 4),
        (3, 9),
        (5, 7),
        (8, 0),
        (4, 3),
        (11, 6),
        (7, 7),
        (6, 3),
    ]:
        probes += [
            (f"{a} + {b} = ", str(a + b)),
            (f">>> len(list(range({a})))\n", str(a)),
            (f">>> max({a}, {b})\n", str(max(a, b))),
        ]
    probes += [
        ("The capital of France is", " Paris"),
        ("The opposite of cold is", " hot"),
        ("One, two, three,", " four"),
        ("The sky is", " blue"),
        ("The opposite of left is", " right"),
        ("The capital of Italy is", " Rome"),
        ("There are seven days in a", " week"),
        ("The largest planet in the Solar System is", " Jupiter"),
        ("The capital of Japan is", " Tokyo"),
        ("Water freezes at 0 degrees", " Celsius"),
    ]
    return anchor, probes


@torch.no_grad()
def text(model, tok, strings, allsteps=False):
    ids = [tok.encode(s, add_special_tokens=False).ids for s in strings]
    n = max(map(len, ids))
    rows = torch.tensor([s + [0] * (n - len(s)) for s in ids], device="cuda")
    out = observe(model, model.model.embed_tokens(rows))
    lens = torch.tensor([len(s) for s in ids], device="cuda")
    ix = (
        torch.arange(n, device="cuda")[None, :] < lens[:, None]
        if allsteps
        else (torch.arange(len(ids), device="cuda"), lens - 1)
    )
    return {k: v[ix].float() for k, v in out.items()}


@torch.no_grad()
def capture(source, bank, dest):
    model, tok = open_model(source)
    data = np.load(bank)
    ids = digit_ids(tok)
    digits = model.model.embed_tokens.weight[ids].detach().float()
    x = inputs(data["spec"], data["data"], digits)
    out = []
    for batch in x.split(128):
        y = observe(model, batch[:, None])
        out.append(y["h"][:, 0].float())
    anchor, probes = questions()
    a = text(model, tok, anchor, True)
    p = text(model, tok, [k for k, v in probes])
    truth = torch.tensor(
        [tok.encode(v, add_special_tokens=False).ids[0] for _, v in probes],
        device="cuda",
    )
    # Independent longer-context reference using the local Dory evaluation corpus if available.
    ref = Path.home() / "NeuronWorkshop/texts/eval_en.i32"
    if ref.exists():
        fi = torch.tensor(
            np.fromfile(ref, dtype="<i4", count=512, offset=84000).astype("int64"),
            device="cuda",
        ).reshape(8, -1)
        v = observe(model, model.model.embed_tokens(fi))
        hguard = v["h"][:, :-1].flatten(0, 1).float()
        truth = torch.cat((truth, fi[:, 1:].flatten()))
    else:
        hguard = p["h"][:0]
    layer = model.model.layers[-1]
    d = {
        "media": torch.cat(out),
        "anchors": a["h"],
        "text": torch.cat([p["h"], hguard]),
        "truth": truth,
        "digits": digits,
        "x": x.float(),
        "alpha": layer.lambda_2.float() * (0.05 / 0.0177),
        "base_signal": p["signal"],
        "base_final": p["residual"],
    }
    for k, v in layer.mlp.state_dict().items():
        d[k] = v
    for k, v in d.items():
        if not torch.isfinite(v).all():
            raise ValueError(k)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    save_file({k: v.contiguous().cpu() for k, v in d.items()}, dest)
    print("captured", [(k, tuple(v.shape)) for k, v in d.items()])
    print("embedding", digits.norm(dim=1).mean().item())


if __name__ == "__main__":
    capture(*sys.argv[1:])
