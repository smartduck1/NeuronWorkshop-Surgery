from tune199 import *
from fit199 import assets, draw
from replay199 import score
from evaluate198 import time_eval
from art199 import run as art
from collections import Counter


def refine_time(m, out):
    # Collect raw scene margins from each temporal path with the question kept fixed.
    old = m.recall
    table = []

    def trial(prompt, poses):
        query = question(m, prompt)[0]
        branch = m.model.layers[34].chronology
        baseline, prev = branch.retrieve(query, poses)
        raw = m.link199.time(pooled(query))
        att = (raw * 12).softmax(-1)
        candidate = F.linear(
            torch.einsum("bt,btij->bij", att.expand(len(poses), -1), poses).flatten(1),
            branch.readout,
        )
        gap = candidate.topk(2).values.diff().neg().flatten()
        change = (att.argmax() != prev.argmax()) & (gap > 5.0)
        final = torch.where(change[:, None], candidate, baseline)
        table.append(
            dict(
                prompt=prompt,
                old=int(prev.argmax()),
                new=int(att.argmax()),
                margin=gap.tolist(),
                use=change.tolist(),
            )
        )
        return [NAMES[i] for i in final.argmax(1).tolist()], att

    try:
        m.recall = trial
        time_eval(m, out)
    finally:
        del m.recall
    old = read(FLOW / "verified/timeline.json")
    new = read(out / "timeline.json")
    data = []
    for a, b, t in zip(old["samples"], new["samples"], table[::3], strict=True):
        need(a["prompt"] == b["prompt"] == t["prompt"], "time ordering")
        data.append(
            dict(
                **t,
                original=a["words"],
                current=a["words"],
                candidate=b["words"],
                task=0,
                truth=old["targets"][a["t"]],
            )
        )
    log("guard time", score(data))
    write(out / "switch.json", data)
    return score(data)


@torch.no_grad()
def run(m, out):
    out.mkdir()
    calibrate(m, out / "draft")
    apply(m, out / "draft")
    temporal = refine_time(m, out)
    # Replace only one parameter at a time while keeping the frozen tensor for ablation.
    live = m.model.layers[19].optic
    layer = m.model.layers[19].imagination
    scale = live.scale.clone()
    parent = load_file(out / "draft/weights.safetensors", device="cuda")[
        "optic.original"
    ]
    table = assets()[1]
    known = read(STUDY / "checked/colors/cases.json")
    results = {}
    for key, seed, n in [
        ("old", 347771, 8),
        ("stress", 2321440, 16),
        ("reserved", 30090013, 16),
    ]:
        torch.manual_seed(seed)
        rows = []
        for hard in [False, True]:
            for i in range(n):
                glyph, pos, size, t, slot = draw(table, 48, True)
                if hard:
                    size = (size * 1.25).clamp(0.7, 1.29)
                    pos = pos * 0.84 + torch.rand_like(pos) * 0.21 - 0.105
                z = layer.paint(glyph, pos, size)
                if hard:
                    z += torch.randn_like(z) * 0.075

                def all_words(value):
                    live.scale.copy_(value)
                    logits = live(z - layer.background)[0]
                    words = m.link199.words(
                        m,
                        logits[
                            torch.arange(len(z), device=z.device)[:, None], slot
                        ].reshape(-1, 8),
                    )
                    return [words[i : i + 3] for i in range(0, len(words), 3)]

                a = all_words(parent)
                b = all_words(scale)
                for j in range(5):
                    k, indices = torch.where(slot == j)
                    pairs = list(zip(k.tolist(), indices.tolist()))
                    answer = [COLORS[v] for v in t[k, indices].tolist()]
                    old = [a[u][i] for u, i in pairs]
                    candidate = [b[u][i] for u, i in pairs]
                    if key == "old":
                        ref = known[len(rows)]
                        need(
                            answer == ref["target"] and old == ref["trial"],
                            "detached mismatch",
                        )
                    rows.append(
                        dict(
                            original=old,
                            current=old,
                            candidate=candidate,
                            truth=answer,
                            task=0,
                            hard=hard,
                            slot=j,
                        )
                    )
        results[key] = score(rows)
        write(out / (key + ".json"), rows)
        log(key, results[key])
    write(out / "refinement.json", dict(time=temporal, spatial=results))
    art(m, out / "art")
