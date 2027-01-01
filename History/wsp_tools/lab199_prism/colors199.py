"""Spatial question checks. Reserve all shape-color combinations and use the exact same words on changed images."""

from load199 import *
from fit199 import draw, assets
from prompts199 import blind_binding
from paint193 import save_image
from learn_thought195 import QUESTIONS
from collections import Counter


@torch.no_grad()
def run(m, out):
    out.mkdir()
    torch.manual_seed(347771)
    layer = m.model.layers[19]
    inner = layer.imagination
    table = assets()[1]
    queries = blind_binding()
    probe = [
        dict(text=q, target=j, choice=m.link199.route(m, q))
        for j, seq in enumerate(queries)
        for q in seq
    ]
    write(out / "phrases.json", probe)
    log(
        "routing",
        sum(
            (r["choice"] if r["choice"] is not None else 5) == r["target"]
            for r in probe
        ),
        len(probe),
    )
    rows = []
    for hard in [False, True]:
        for i in range(8):
            glyph, pos, size, t, slot = draw(table, 48, True)
            if hard:
                size = (size * 1.25).clamp(0.7, 1.29)
                pos = pos * 0.84 + torch.rand_like(pos) * 0.21 - 0.105
            z = inner.paint(glyph, pos, size)
            if hard:
                z += torch.randn_like(z) * 0.075
            for j in range(5):
                k, idx = torch.where(slot == j)
                q = queries[j][i % 4]
                target = [COLORS[c] for c in t[k, idx].tolist()]
                base = m.inspect_latent(z[k], q, True)
                trial = m.inspect_latent(z[k], q)
                shuffled = m.inspect_latent(z[k].roll(1, 0), q)
                rows.append(
                    dict(
                        prompt=q,
                        hard=hard,
                        slot=j,
                        target=target,
                        base=base,
                        trial=trial,
                        shuffled=shuffled,
                    )
                )
            if i == 0:
                for q in sum(QUESTIONS, []):
                    need(
                        m.inspect_latent(z[:12], q)
                        == m.inspect_latent(z[:12], q, True),
                        "edge task changed",
                    )
    write(out / "cases.json", rows)
    metrics = {}
    for mode in [False, True]:
        s = Counter(n=0, lost=0, base=0, trial=0, shuffled=0)
        for r in rows:
            if r["hard"] != mode:
                continue
            for a, b, c, d in zip(
                r["target"], r["base"], r["trial"], r["shuffled"], strict=True
            ):
                s.update(
                    dict(
                        n=1,
                        base=int(b == a),
                        trial=int(c == a),
                        lost=int(b == a != c),
                        shuffled=int(d == a),
                    )
                )
        metrics["hard" if mode else "standard"] = dict(s)
    log("latent scores", metrics)
    samples = []
    for k, pairs in enumerate(
        [
            ["red star", "blue moon", "green tree"],
            ["teal apple", "orange drop", "pink heart"],
            ["yellow cloud", "purple flower", "blue fish"],
        ]
    ):
        q = (
            "Imagine a "
            + pairs[0]
            + " on the left, a "
            + pairs[1]
            + " in the middle, and a "
            + pairs[2]
            + " on the right."
        )
        objects = [dict(zip(("color", "shape"), s.split())) for s in pairs]
        rgb, fields, plan = m.compose_design(q, objects)
        labels = []
        for side in ["left", "middle", "right"]:
            ask = "What color is on the " + side + "?"
            labels.append(
                dict(
                    question=ask,
                    old=m.inspect_latent(fields, ask, True),
                    now=m.inspect_latent(fields, ask),
                    mirror=m.inspect_latent(fields.flip(-1), ask),
                )
            )
        for j, r in enumerate(rgb):
            save_image(r, out / f"design{k}-{j}.png")
        log(pairs, labels)
        samples.append(dict(prompt=q, pairs=pairs, labels=labels, plans=plan))
    write(
        out / "summary.json",
        dict(model=m.digest, metrics=metrics, edge_answer_checks=288, examples=samples),
    )
