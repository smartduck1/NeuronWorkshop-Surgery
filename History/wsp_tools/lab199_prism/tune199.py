"""Small, named, reversible interventions on the image and language branches."""

from load199 import *
from safetensors.torch import save_file


def bank(m):
    from bridge199 import linear

    groups = [
        "orange amber gold golden copper fiery warm vermilion honey peach",
        "teal cyan blue azure turquoise sapphire indigo icy aquamarine cobalt",
        "pink violet purple magenta fuchsia lavender rose lilac mauve plum",
        "lake on left right at moon ringed middle planet a the warmest scene glowing above bright view picture center sun reflected sun valley mountain sky mountains distant in shining this with water sea over and of light luminous orbital to art landscape foreground tones a planet glowing universe big ring marble swirling vortex horizon city ",
    ]
    ids = {}
    for k, group in enumerate(groups):
        for word in group.split():
            for form in (word, " " + word):
                tokens = m.tokenizer.encode(form, add_special_tokens=False).ids
                if len(tokens) == 1:
                    ids[tokens[0]] = k
    e = m.model.embed_tokens.weight
    w, b = linear(
        F.normalize(e[list(ids)].float()).cpu(),
        F.one_hot(torch.tensor(list(ids.values())), 4),
        0.01,
    )
    return w, b


def calibrate(m, folder):
    folder.mkdir()
    w, b = bank(m)
    scale = m.model.layers[19].optic.scale.detach().cpu()
    capture = {
        "palette.weight": w,
        "palette.bias": b,
        "optic.original": scale,
        "optic.scale": scale * 1.2,
    }
    save_file(capture, folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            source=sha(__file__),
            model=m.digest,
            weights=sha(folder / "weights.safetensors"),
            time_gap=5.0,
            attention_gain=1.2,
        ),
    )


def apply(m, folder, spatial=True, styling=True):
    lock = read(folder / "lock.json")
    need(
        m.digest == lock["model"]
        and sha(folder / "weights.safetensors") == lock["weights"],
        "revision drift",
    )
    weights = load_file(folder / "weights.safetensors", device="cuda")
    if spatial:
        scale = m.model.layers[19].optic.scale
        need(
            torch.equal(weights["optic.original"], scale),
            "already applied or different starting point",
        )
        with torch.no_grad():
            scale.copy_(weights["optic.scale"])
    if styling:
        p = nn.Linear(2560, 4).cuda()
        p.load_state_dict(
            dict(weight=weights["palette.weight"], bias=weights["palette.bias"])
        )
        m.link199.inks = p.eval().requires_grad_(False)
    return m
