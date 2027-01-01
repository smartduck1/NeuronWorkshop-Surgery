"""Trace character identity through early, recurrent and final Dory states without using any speech input."""

from common192 import *
from melded import load, torch, np
from safetensors.torch import save_file
from string import ascii_letters, digits

ABC = " " + ascii_letters + digits + "!\"$%&'()*+,-./:;<=>?"


def formatted(text):
    text = " ".join(text.split())
    need(
        0 < len(text) <= 192 and all(ch in ABC for ch in text),
        "use 1 to 192 printable English characters",
    )
    return "<en>" + text + ("" if text[-1] in ".!?" else ".") + "</en>"


def char_ids(tok, text):
    data = [tok.encode(ch, add_special_tokens=False).ids for ch in text]
    need(all(len(d) == 1 for d in data), "character has no unique input token")
    return [x[0] for x in data]


def states(model, ids=None, *, embeds=None):
    stash = []

    def take(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        stash.append(x.float().clone())

    hooks = [model.model.layers[j].register_forward_hook(take) for j in [0, 19]]
    try:
        out = model.model(
            input_ids=ids, inputs_embeds=embeds, use_cache=False
        ).last_hidden_state
    finally:
        for h in hooks:
            h.remove()
    need(len(stash) == 3, "expected one early and two recurrent visits")
    return [torch.nn.functional.normalize(v, dim=-1) for v in stash] + [out.float()]


@torch.inference_mode()
def capture(folder, dest):
    need(not dest.exists(), "choose fresh calibration")
    m, t = load(folder)
    rng = np.random.default_rng(192906)
    # Includes random punctuation/letters and random word sequences for both foreign and familiar contexts.
    vocab = "river blue turn on the light new all old stone copper jump paper north pretty where step and mark calm window road clock yes soft good land still moon fast for before never line near left call return hill falls coffee think work music train welcome sky red why light green today friend give easy violet speak wheel again".split()

    def phrase(i):
        if i % 3 == 0:
            return "".join(rng.choice(list(ABC), 56))
        z = list(" ".join(rng.choice(vocab, 18))[:56].ljust(56))
        for j in rng.choice(56, size=8, replace=False):
            z[j] = str(rng.choice(list(ABC)))
        return "".join(z)

    samples = [formatted(phrase(i)) for i in range(224)]

    def fix(s):
        return (s + " " * 64)[:64]

    rows = [fix(s) for s in samples]
    chars = torch.tensor([[ABC.index(ch) for ch in s] for s in rows])
    tokens = torch.tensor([char_ids(t, s) for s in rows], device="cuda")
    buf = []
    for i, x in enumerate(tokens.split(8)):
        a = states(m, x)
        buf.append(torch.stack(a, 1).half().cpu())
        if i % 5 == 0:
            print(i, len(buf), flush=True)
    need(len(set(char_ids(t, ABC))) == len(ABC), "ambiguous tokens")
    data = {
        "features": torch.cat(buf),
        "labels": chars,
        "tokens": torch.tensor(char_ids(t, ABC)),
        "raw": m.model.embed_tokens.weight[char_ids(t, ABC)].cpu().contiguous(),
    }
    save_file(
        data,
        dest,
        metadata={"host": read(folder / "experiment.json")["model"], "alphabet": ABC},
    )
    print("stored", data["features"].shape)


if __name__ == "__main__":
    capture(*(Path(x) for x in sys.argv[1:]))
