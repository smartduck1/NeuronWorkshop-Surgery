"""Direct, bounded controller edits fitted only to first-choice margins on development data."""

from ink_native import InkSession, base, edit
from live_rubric import reviewed
from repair import directions, causal, confirm, loadrun
from wsp_q4_trace import check, save, sha, read
import numpy as np
from pathlib import Path
from scipy.optimize import linprog
import sys


def screen(b, deck, p, q):
    forks = directions(deck, p, q)
    wanted = [k for k in deck if reviewed(deck[k], p[k]) or reviewed(deck[k], q[k])]
    scores = {}
    book = []

    def trial(spec):
        spec = tuple(round(float(x), 6) for x in spec)
        if spec in scores:
            return scores[spec]
        m = []
        solved = []
        for k, (t, watch, old) in forks.items():
            row, _ = b.run(deck[k], spec, "fit", watch=watch)
            ok = reviewed(deck[k], row)
            if ok:
                solved.append(k)
            if len(row["ids"]) <= t or row["ids"][:t] != p[k]["ids"][:t]:
                m.append(-3.0 if not ok else 0.1)
            else:
                s = row["scores"][t]
                m.append(
                    s["watched"][0]
                    - (s["logits"][1] if s["preferred"] == watch[0] else s["logits"][0])
                )
        misses = [k for k in forks if k not in solved]
        book.append(
            dict(
                spec=spec,
                missing=misses,
                margin=m,
                old=sum(forks[k][2] for k in misses),
            )
        )
        scores[spec] = np.asarray(m)
        print(len(book), spec, misses, flush=True)
        return scores[spec]

    for x, w in [
        (0, 0),
        (1, 1),
        (1, 0),
        (0, 1),
        (0.25, 0),
        (0.5, 0),
        (0.75, 0),
        (0.5, 1),
    ]:
        trial((x,) * 4 + (w, w))

    def loss(r):
        return (
            len(r["missing"]) + r["old"] * 2,
            r["old"],
            -sum(min(v, 0.15) for v in r["margin"]),
        )

    for radius in (0.55, 0.32, 0.2):
        best = min(book, key=loss)
        z = np.array(best["spec"][:4])
        flags = best["spec"][4:]

        def eval4(x):
            return trial(tuple(x) + flags)

        old = eval4(z)
        distances = np.where(z > 0.5, -radius, radius)
        jac = np.array(
            [(eval4(z + v) - old) / h for v, h in zip(np.diag(distances), distances)]
        ).T
        # Maximise worst original answer margin, with slack for mutually incompatible flips.
        n = len(forks)
        bounds = [
            (max(-0.5 - u, -radius * 1.35), min(1.5 - u, radius * 1.35)) for u in z
        ] + [(0, None)] * n
        priority = [4.0 if f[2] else 1.0 for f in forks.values()]
        for gap in (0.08, 0.28):
            opt = linprog(
                [0.0] * 4 + priority,
                A_ub=np.hstack((-jac, -np.eye(n))),
                b_ub=old - gap,
                bounds=bounds,
            )
            check(opt.success, "margin fit failure")
            eval4(z + opt.x[:4])
        if not min(book, key=loss)["missing"]:
            break
    shortlist = [a for a in sorted(book, key=loss) if a["spec"] not in (base, edit)][:4]
    for a in shortlist:
        dropped = []
        for k in wanted:
            if k in forks:
                continue
            row = b.run(deck[k], a["spec"], "protect")[0]
            if not reviewed(deck[k], row):
                dropped.append(k)
        a["lost_outside_fit"] = dropped
        print("protect", a["spec"], dropped, flush=True)
        if not dropped and not a["missing"]:
            break
    selected = min(
        [a for a in shortlist if "lost_outside_fit" in a],
        key=lambda a: (
            len(a["lost_outside_fit"]) + a["old"],
            len(a["missing"]) + len(a["lost_outside_fit"]),
            loss(a),
        ),
    )
    return dict(forks=forks, book=book, selected=selected)


def run(source, dest):
    plan = read(source / "plan.json")
    deck = plan["deck"]
    rows = loadrun(source / "run")
    p, q = [
        {r["id"]: r for r in rows if r["tag"] == "parent" and tuple(r["spec"]) == s}
        for s in (base, edit)
    ]
    dest.mkdir(exist_ok=False)
    hold = plan["reserve"]
    save(
        dest / "plan.json",
        dict(
            source=sha(source / "run/complete.json"), deck=deck, reserve=hold, passes=2
        ),
    )
    with InkSession(dest / "run") as b:
        save(dest / "causes.json", causal(b, deck, p, q, base, edit, True))
        results = screen(b, deck, p, q)
        pick = tuple(results["selected"]["spec"])
        artifact = dest / "proposal.safetensors"
        results["weights"] = b.weights.persist(pick, artifact)
        save(dest / "frozen.json", results)
        print("frozen", pick, flush=True)
        # Load from disk once and prove the in-memory packed factors are the file.
        check(b.weights.pack(artifact) == b.weights.pack(pick), "materialization")
        a = b.run(next(iter(deck.values())), artifact, "interchange")[0]
        c = b.run(next(iter(deck.values())), pick, "interchange")[0]
        check(a["ids"] == c["ids"] and a["mask"] == c["mask"], "reload")
        test = confirm(b, deck, {"proposal": pick}, "dev")
        print("dev", test, flush=True)
        reserve = confirm(
            b, hold, {"base": base, "donor": edit, "proposal": pick}, "reserve"
        )
        print("reserve", reserve, flush=True)
    save(
        dest / "summary.json",
        dict(dev=test, reserve=reserve, receipt=sha(dest / "run/complete.json")),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
