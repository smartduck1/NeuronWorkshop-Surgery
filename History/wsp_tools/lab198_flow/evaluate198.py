"""Cold-check all old cases, then evaluate new cases. Original answers and better answers must both survive."""

from load198 import *
from map198 import prior, panel, visual_cases, reserved, blind, extra, novel, decode
from fit_exchange196 import leading
from test_numbers198 import battery
from rescue197 import inputs, target, teacher, colors, paint, frame
from collections import Counter


def summarize(rows):
    s = Counter(
        n=0,
        wins=0,
        losses=0,
        retained=0,
        recovered=0,
        after=0,
        base=0,
        prior_wins=0,
        prior_losses=0,
    )
    for r in rows:
        for g, x, y, z in zip(
            r["truth"], r["original"], r["edited"], r["current"], strict=True
        ):
            s.update(
                dict(
                    n=1,
                    base=int(x == g),
                    after=int(z == g),
                    wins=int(x != g == z),
                    losses=int(x == g != z),
                    prior_wins=int(x != g == y),
                    prior_losses=int(x == g != y),
                    retained=int(x != g == y == z),
                    recovered=int(x == g == z and y != g),
                )
            )
    return dict(s)


@torch.no_grad()
def language(m, dest):
    rows = prior()
    xs, ys = panel(m, "independent")
    poses = visual_cases(m)
    signals = {
        "independent": xs,
        "wording": xs,
        "replay": xs,
        "new_poses": [poses] * 4,
        "replay_poses": [poses] * 4,
    }
    for name in ["new", "prior"]:
        signals[name] = panel(m, name)[0]
    for i, r in enumerate(rows):
        r["current"] = m.answer_event(r["prompt"], signals[r["panel"]][r["task"]])
        if not i % 40:
            log("replay", i)
    sets = {
        "target": [r for r in rows if r["panel"] == "new" and r["task"] == 1],
        "previous": [r for r in rows if r["panel"] in ["wording", "new_poses"]],
        "all_known": rows,
    }
    results = {k: summarize(v) for k, v in sets.items()}
    log(results)
    write(dest / "known.json", rows)
    for label, questions in [
        ("fresh", reserved()),
        ("blind", blind()),
        ("extra", extra()),
    ]:
        findings = []
        for t, phrases in enumerate(questions):
            for q in phrases:
                query = question(m, q)
                base = decode(m, query, xs[t])
                current = m.answer_event(q, xs[t])
                findings.append(
                    dict(
                        prompt=q,
                        task=t,
                        truth=ys[t],
                        original=base,
                        edited=base,
                        current=current,
                    )
                )
        write(dest / (label + ".json"), findings)
        results[label] = summarize(findings)
        log(label, results[label])
    write(
        dest / "summary.json",
        dict(
            model=m.digest,
            results=results,
            clean=results["target"]["retained"] == 251
            and results["previous"]["retained"] == 86
            and results["previous"]["recovered"] == 18
            and all(r["losses"] == 0 for r in results.values()),
        ),
    )


@torch.no_grad()
def time_eval(m, dest):
    torch.manual_seed(98777)
    z, y, cut, *_ = inputs()
    y2 = y[cut == 2]
    f = z[cut == 2]
    ix = torch.cat([torch.where(y2 == k)[0][:24] for k in range(4)])
    now = frame(torch.randn(len(ix), 6, device="cuda"))
    earlier = frame(torch.randn(len(ix), 6, device="cuda"))
    future = teacher(target(y2[ix])) @ now
    kinds = torch.randint(3, (len(ix),), device="cuda")
    a, b = [paint(r, m.visual_atlas(), kinds) for r in [earlier, now]]
    poses = torch.cat(
        [
            m.observe_time(a[j : j + 16], b[j : j + 16], f[ix][j : j + 16])[0]
            for j in range(0, len(ix), 16)
        ]
    )
    targets = [colors(r) for r in [earlier, now, future]]
    samples = []
    for t, phrases in enumerate(novel()):
        for q in phrases:
            words, role = m.recall(q, poses)
            swapped, _ = m.recall(q, poses.roll(1, 1))
            repeated, _ = m.recall(q, poses[:, 1:2].expand_as(poses))

            def ok(x):
                return sum(a == b for a, b in zip(x, targets[t], strict=True))

            samples.append(
                dict(
                    prompt=q,
                    t=t,
                    p=role[0].tolist(),
                    predicted=int(role.argmax()),
                    n=len(ix),
                    correct=ok(words),
                    swap=ok(swapped),
                    only_present=ok(repeated),
                    words=words,
                )
            )
    score = {
        k: sum(r[k] for r in samples) for k in ["n", "correct", "swap", "only_present"]
    }
    score.update(
        roles=sum(r["t"] == r["predicted"] for r in samples), prompts=len(samples)
    )
    log("timeline", score)
    write(dest / "timeline.json", dict(results=score, targets=targets, samples=samples))


@torch.no_grad()
def run(m, dest):
    dest.mkdir()
    log("loaded", m.digest)
    write(dest / "arithmetic.json", battery(m.model.layers[19].number, 384))
    time_eval(m, dest)
    language(m, dest)


if __name__ == "__main__":
    run(load_flow(), Path(sys.argv[1]))
