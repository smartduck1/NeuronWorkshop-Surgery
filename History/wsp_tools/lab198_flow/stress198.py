"""Different recordings and independent poses. Compare edited and original paths on the same hidden state."""

from evaluate198 import *
from cortex196 import WORDS
from map198 import extra, blind, reserved
from time198 import Routed


@torch.no_grad()
def check(m, out):
    out.mkdir()
    groups = extra()
    pool, y, fold, refs, _ = inputs()
    torch.manual_seed(39812)
    ix = torch.cat([torch.where((fold == 1) & (y == k))[0][:32] for k in range(4)])
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    labels = y[ix]
    correct = teacher(target(labels)) @ p
    rgb = paint(p, m.visual_atlas(), torch.randint(3, (len(ix),), device="cuda"))
    x = torch.cat(
        [
            m.predict(rgb[j : j + 16], pool[ix[j : j + 16]])[-1]
            for j in range(0, len(ix), 16)
        ]
    )
    counts = [
        torch.where((fold == 1) & (y >= a) & (y < b))[0][:24]
        for a, b in [(0, 8), (8, 18), (18, 28)]
    ]
    take = torch.cat(counts)
    block = m.model.layers[19]
    audio = block.hearing(block.mlp, pool[take])[0]
    sig = compose(p[: len(take)], correct[: len(take)], audio)
    tokens = sum(
        ([kind] * len(s) for kind, s in zip(["speech", "sound", "music"], counts)), []
    )
    targets = [colors(p), colors(correct), tokens, [WORDS[j] for j in labels.tolist()]]
    need(all(refs[j]["split"] == 1 for j in ix.tolist()), "crossed folds")
    write(
        out / "panel.json",
        dict(
            source="validation fold from 196, held out of the 197 language repairs",
            files=[refs[j]["digest"] for j in torch.cat([ix, take]).tolist()],
            prompts=groups,
            seed=39812,
            model=m.digest,
        ),
    )
    rows = []
    for t, phrases in enumerate(groups):
        for q in phrases:
            features = [x, x, sig, x][t]
            base = decode(m, question(m, q), features)
            actual = m.answer_event(q, features)
            rows.append(
                dict(
                    task=t,
                    prompt=q,
                    truth=targets[t],
                    original=base,
                    edited=base,
                    current=actual,
                )
            )
    log("new recordings", summarize(rows))
    write(out / "panel-results.json", dict(rows=rows, results=summarize(rows)))


if __name__ == "__main__":
    check(load_flow(), Path(sys.argv[1]))
