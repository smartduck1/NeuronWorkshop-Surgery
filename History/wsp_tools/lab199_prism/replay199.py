"""Compare every earlier answer on matched internal states. Quantify gains lost, even when the net score rises."""

from load199 import *
from evaluate198 import panel, visual_cases, decode, time_eval
from dissect198 import collection
from guard198 import guard
from prompts199 import blind_event
from cortex196 import compose
from collections import Counter


def score(rows):
    s = Counter(
        n=0,
        before=0,
        after=0,
        gained=0,
        lost=0,
        protected=0,
        kept=0,
        restored=0,
        noncolors=0,
    )
    for r in rows:
        for a, b, c, g in zip(
            r["original"], r["current"], r["candidate"], r["truth"], strict=True
        ):
            s.update(
                dict(
                    n=1,
                    before=int(b == g),
                    after=int(c == g),
                    gained=int(c == g != b),
                    lost=int(b == g != c),
                    protected=int(a != g == b),
                    kept=int(a != g == b == c),
                    restored=int(a == g == c),
                    noncolors=int(r["task"] < 2 and b not in NAMES),
                )
            )
    return dict(s)


@torch.no_grad()
def run(m, out):
    out.mkdir()
    need(guard()["passed"], "prior gate broken")
    from stress198 import inputs, frame, teacher, target
    from evaluate198 import colors
    from cortex196 import WORDS

    torch.manual_seed(39812)
    pool, y, fold, refs, _ = inputs()
    ix = torch.cat([torch.where((fold == 1) & (y == k))[0][:32] for k in range(4)])
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    future = teacher(target(y[ix])) @ p
    counts = [
        torch.where((fold == 1) & (y >= a) & (y < b))[0][:24]
        for a, b in [(0, 8), (8, 18), (18, 28)]
    ]
    take = torch.cat(counts)
    block = m.model.layers[19]
    heard = block.hearing(block.mlp, pool[take])[0]
    tag = compose(p[: len(take)], future[: len(take)], heard)
    x = collection(m, 1, 39812)[0]
    independent = panel(m, "independent")[0]
    additional = [visual_cases(m)] * 4
    cases = dict(
        independent=independent,
        wording=independent,
        replay=independent,
        new_poses=additional,
        replay_poses=additional,
        new=panel(m, "new")[0],
        prior=panel(m, "prior")[0],
        separate=[x, x, tag, x],
    )
    for key, start, seed in [("pose", 32, 887781), ("replication", 64, 1427599)]:
        cases[key] = [collection(m, 1, seed, start)[0]] * 4
    root = FLOW / "resolved"
    results = {}
    for key in ["known", "fresh", "blind", "extra", "separate", "pose", "replication"]:
        path = "separate/panel-results.json" if key == "separate" else key + ".json"
        v = read(root / path)
        rows = v if isinstance(v, list) else v["rows"]
        for i, r in enumerate(rows):
            name = r.get("panel", key if key in cases else "independent")
            baseline, trial, role = m.pair_event(r["prompt"], cases[name][r["task"]])
            need(
                baseline == r["current"],
                "old path changed " + str((name, r["prompt"], i)),
            )
            r.update(candidate=trial, role=role)
            if i % 50 == 0:
                log(key, i)
        results[key] = score(rows)
        log(key, results[key])
        write(out / (key + ".json"), rows)
        if key == "known":
            results["251"] = score(
                [r for r in rows if r["panel"] == "new" and r["task"] == 1]
            )
            results["86"] = score(
                [r for r in rows if r["panel"] in ("new_poses", "wording")]
            )
    # Previously unused question templates and new pose seed. Audio recordings are reused.
    fresh, now, later = collection(m, 1, 38860271, 15)
    labels = [
        now,
        later,
        sum(([v] * len(s) for v, s in zip(["speech", "sound", "music"], counts)), []),
        [WORDS[int(j)] for j in y[ix].tolist()],
    ]
    rows = []
    for task, phrases in enumerate(blind_event()):
        for q in phrases:
            base, trial, role = m.pair_event(q, tag if task == 2 else fresh)
            rows.append(
                dict(
                    task=task,
                    prompt=q,
                    current=base,
                    original=base,
                    candidate=trial,
                    truth=labels[task],
                    role=role,
                )
            )
    results["novel"] = score(rows)
    log("novel", results["novel"])
    write(out / "novel.json", rows)
    ok = all(s["lost"] == 0 and s["kept"] == s["protected"] for s in results.values())
    write(out / "metrics.json", dict(model=m.digest, panels=results, clean=ok))
    # Compare old attention and a separately calibrated time branch, without promoting it on net score.
    if hasattr(m.link199, "inks"):
        return
    original = m.recall
    try:
        m.recall = m.temporal
        time_eval(m, out)
    finally:
        del m.recall
    old = read(FLOW / "verified/timeline.json")
    trial = read(out / "timeline.json")
    need(old["targets"] == trial["targets"], "timeline mismatch")
    comp = score(
        [
            dict(
                original=a["words"],
                current=a["words"],
                candidate=b["words"],
                truth=old["targets"][a["t"]],
                task=0,
            )
            for a, b in zip(old["samples"], trial["samples"], strict=True)
        ]
    )
    log("alternative time", comp)
    write(out / "time-contrast.json", comp)
    need(ok, "lost an old answer")
