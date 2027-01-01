"""Holdout checks with the actual physical checkpoint. Judges run only after the full forward pass."""

from mind195 import *
from fit195 import fold, teacher, compliance, cache
from thought195 import read_words
from paint193 import pixels

QUESTIONS = [
    [
        "Which edge is closer, left or right?",
        "Is there less room at the left or at the right?",
    ],
    [
        "Which edge is closer, top or bottom?",
        "Is there less room at the top or at the bottom?",
    ],
]


def grade(actual, goal):
    diff = actual - goal[:, None]
    distance = (diff * diff.new_tensor([256, 192])).norm(dim=-1).mean(-1)
    ok = torch.stack([compliance(x, goal) for x in actual.unbind(1)], 1)
    return dict(
        n=len(actual),
        hits=ok.sum(0).tolist(),
        errors=distance.mean(0).tolist(),
        median=distance.median(0).values.tolist(),
        better=int((distance[:, -1] < distance[:, 0]).sum()),
        wins=int((ok[:, -1] & ~ok[:, 0]).sum()),
        losses=int((~ok[:, -1] & ok[:, 0]).sum()),
        hit_mask=ok.tolist(),
        dist=distance.tolist(),
        positions=actual.tolist(),
    )


def evaluate_words(m, fields, net, out):
    words = {}
    for axis, questions in enumerate(QUESTIONS):
        for i, ask in enumerate(questions):
            h = question(m, ask)
            base = m.tokenizer.decode([int(m.lm_head(h[-1]).argmax(-1).item())])
            blank = read_words(m, h, net.background.expand(1, 4, 48, 64))[0]
            words[str(axis) + "_" + str(i)] = dict(
                ask=ask, text_only=base, blank=blank, words=read_words(m, h, fields)
            )
    write(out / "words.json", words)
    log("internal answers recorded before RGB decoding")


def decode(net, fields, out, name, indices=None):
    if indices is None:
        indices = range(len(fields))
    for ix in range(0, len(indices), 4):
        sub = indices[ix : ix + 4]
        rgb = net(fields[list(sub)]).clamp(0, 1)
        need(torch.isfinite(rgb).all(), "unstable render")
        for i, z in zip(sub, rgb):
            with (out / (name + "_" + str(i) + ".png")).open("xb") as f:
                pixels(z).save(f, format="PNG", compress_level=1)


@torch.no_grad()
def evaluate(m, out):
    out.mkdir()
    frozen = read(WORK / "run3/locked.json")
    need(
        read(WORK / "DoryMind/experiment.json")["imagination"] == frozen["weights"],
        "wrong frozen model",
    )
    need(
        sha(WORK / "augmented/new.npz") == sha(WORK / "corpus/new.npz"), "changed cases"
    )
    prov = dict(
        model=m.digest,
        split=sha(WORK / "augmented/split.json"),
        code=sha(__file__),
        lock=sha(WORK / "run3/locked.json"),
        threshold=0.16,
        questions=QUESTIONS,
        measure="First and last placement, visible ink threshold 0.49, margin ties reported, distinct if >8 pixels. Keep all examples.",
    )
    write(out / "protocol.json", prov)
    d = fold("new")
    rows = read(WORK / "augmented/phrases.json")[2]
    text = represent(m, [r["text"] for r in rows])
    need(torch.equal(text, cache("new")), "live text differs from captured input")
    text = text[d["prompt"]]
    art, reps = m.imagery()
    glyph = make_content(art, reps, d["shape"], d["color"])
    layer = m.model.layers[19]
    net = layer.imagination
    outputs = {}
    # Inference receives raw English representations and object latents. Group IDs are reserved for the judge.
    frames = {}
    for condition in ["steady", "drift"]:
        shift = d["offset"] if condition == "drift" else torch.zeros_like(d["offset"])
        for mode in ["live", "blank", "shuffled", "layer18"]:
            parts = []
            seen = []
            block = m.model.layers[18].mlp if mode == "layer18" else layer.mlp
            for i in range(0, len(text), 48):
                ix = slice(i, i + 48)
                q, history, _ = net(
                    block,
                    text[ix],
                    glyph[ix],
                    d["size"][ix],
                    shift[ix],
                    2,
                    "live" if mode == "layer18" else mode,
                )
                parts.append(q)
                if mode == "live":
                    seen.append(torch.stack(history, 1))
            plans = torch.cat(parts)
            need(torch.isfinite(plans).all(), "invalid proposal")
            if mode == "live":
                frames[condition] = torch.cat(seen)
            if mode in ["blank", "shuffled"]:
                need(torch.equal(plans[:, 0], draft), "initial conditions changed")
            else:
                draft = plans[:, 0]
            outputs[condition + "_" + mode] = plans + shift[:, None]
    # Move an identical first draft in opposite directions. Only the sensory field reaches the language residual.
    moves = torch.tensor(
        [[-0.146, -0.154], [0.146, -0.154], [-0.146, 0.154], [0.146, 0.154]],
        device="cuda",
    )
    first = outputs["steady_live"][:, 0]
    pair = torch.cat([net.paint(glyph, first + move, d["size"]) for move in moves])
    evaluate_words(
        m, torch.cat([pair, frames["steady"][:, 0], frames["steady"][:, 2]]), net, out
    )
    goal = teacher(d["group"], d["size"])
    results = {}
    for k, v in outputs.items():
        r = grade(v, goal)
        results[k] = r
        log(k, r["hits"], r["errors"], r["wins"], r["losses"])
    write(out / "layout.json", results)
    write(
        out / "details.json",
        [
            dict(
                brief=rows[t]["text"],
                label=rows[t]["group"],
                goal=q,
                objects=[
                    dict(shape=SHAPES[u], color=COLORS[v], size=s)
                    for u, v, s in zip(a, b, c)
                ],
            )
            for t, q, a, b, c in zip(
                d["prompt"].tolist(),
                goal.tolist(),
                d["shape"].tolist(),
                d["color"].tolist(),
                d["size"].tolist(),
            )
        ],
    )
    net_rgb = load_decoder(art)
    decode(net_rgb, pair, out, "pair")
    log("pair decoded")
    for key, x in frames.items():
        for step in [0, 2, 1]:
            decode(
                net_rgb,
                x[:, step],
                out,
                key + str(step),
                list(range(0, len(text), 10)) if step == 1 else None,
            )
            log("decoded", key, step)
    write(
        out / "complete.json",
        dict(
            model=m.digest,
            outputs=len(list(out.glob("*.png"))),
            state=sha(out / "layout.json"),
            words=sha(out / "words.json"),
        ),
    )


if __name__ == "__main__":
    evaluate(load_mind(WORK / "DoryMind"), Path(sys.argv[1]))
