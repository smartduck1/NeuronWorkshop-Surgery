"""Repair 196 by satisfying whole-direction constraints, without a question switch at inference."""

from base197 import *
from load196 import *
from fit_ears196 import inputs, target
from fit_turn196 import teacher
from bench196 import colors
from intervene196 import temporary
from branch196 import PARAM
import hashlib


def constrained(delta, freeze, retain):
    # Minimum Frobenius change to an existing proposal subject to A(new)=0 and B(new)=B(old).
    need(
        all(x.ndim == 2 and torch.isfinite(x).all() for x in [delta, freeze, retain]),
        "invalid response",
    )
    d = delta.double()
    fields = torch.cat([freeze, retain]).double()
    wanted = torch.cat(
        [
            torch.zeros(len(freeze), len(delta), device=d.device, dtype=d.dtype),
            retain.double() @ d.T,
        ]
    )
    u, s, v = torch.linalg.svd(fields, full_matrices=False)
    keep = s > s.max() * 1.0e-8
    adjust = ((wanted - fields @ d.T).T @ u[:, keep] / s[keep]) @ v[keep]
    out = (d + adjust).to(delta.dtype)
    residue = float((fields @ out.double().T - wanted).abs().max())
    need(residue < 2.0e-5, "incompatible response constraints")
    return out, dict(
        error=residue,
        rank=int(keep.sum()),
        changed_fraction=float(adjust.norm() / d.norm()),
    )


def new_questions():
    return [
        [
            "Which color is at the front of the cube right now?",
            "Prior to the turn, what color is in front?",
            "At the beginning, which side color points out?",
            "Before it spins, which color is looking towards us?",
        ],
        [
            "When the movement is over, what color faces the camera?",
            "After the cube turns, identify its front color.",
            "What shade faces us once the spin finishes?",
            "Predict which colored face will be pointing at the viewer.",
        ],
        [
            "Which type of audio are you hearing?",
            "Does this contain music, a sound or speech?",
            "What is the audio class?",
        ],
        [
            "What word did the speaker say?",
            "Which instruction can you hear?",
            "Identify the command you heard.",
        ],
    ]


@torch.no_grad()
def fit(m, out):
    lock = read(SITE / "guarded/lock.json")
    bank = SITE / "guarded/edit.safetensors"
    need(lock["model"] == m.digest and sha(bank) == lock["sha"], "wrong edit")
    report = read(SITE / "guarded/effects.json")
    need(report["lock"] == sha(SITE / "guarded/lock.json"), "outcomes changed")
    # Freeze entire response directions on any lost answer, without entering the per-trial labels.
    protected = set(lock["protected"])
    retained = set()
    for row in report["rows"]:
        if row["losses"]:
            protected.add(row["question"])
        elif row["wins"]:
            retained.add(row["question"])
    need(not retained.intersection(protected), "conflicting directions")
    fresh = sum(new_questions(), [])
    used = (
        protected
        | retained
        | {r["question"] for r in report["rows"]}
        | set(sum(lock["training"], []))
    )
    need(not set(fresh).intersection(used), "overlap")

    def rows(ls):
        return torch.cat(
            [F.normalize(question(m, s)[0][:, -1].float()) * 32 for s in sorted(ls)]
        )

    d = load_file(bank, device="cuda")["delta"]
    change, info = constrained(d, rows(protected), rows(retained))
    param = m.get_parameter(PARAM)
    need(float(change.norm()) <= float(param.norm()), "budget")
    save_file({"delta": change.cpu().contiguous()}, out / "edit.safetensors")
    write(
        out / "lock.json",
        dict(
            parent=m.digest,
            source=sha(__file__),
            old=sha(bank),
            outcomes=sha(SITE / "guarded/effects.json"),
            weight=PARAM,
            info=info,
            relative=float(change.norm() / param.norm()),
            digest=sha(out / "edit.safetensors"),
            protected=sorted(protected),
            retained=sorted(retained),
            new_questions=new_questions(),
            seed=71973,
            selection="freeze original response on every direction with any loss, preserve whole update on directions with only gains",
        ),
    )
    return change


@torch.no_grad()
def panel(m, mode):
    feat, y, fold, *_ = inputs()
    feat = feat[fold == 2]
    y = y[fold == 2]
    if mode == "prior":
        last = read(SITE / "checks/paired.json")
        ix = last["which"]
        p = torch.tensor(last["poses"], device="cuda")
        kinds = torch.arange(80, device="cuda").repeat(4) % 3
    else:
        n, start, seed = (64, 80, 196911) if mode == "new" else (32, 144, 71973)
        torch.manual_seed(seed)
        ix = torch.cat([torch.where(y == k)[0][start : start + n] for k in range(4)])
        need(len(ix) == 4 * n, "insufficient voice clips")
        p = frame(torch.randn(4 * n, 6, device="cuda"))
        kinds = torch.randint(3, (4 * n,), device="cuda")
    rgb = paint(p, m.visual_atlas(), kinds)
    truth = teacher(target(y[ix])) @ p
    signals = torch.cat(
        [
            m.predict(rgb[b : b + 20], feat[ix][b : b + 20])[-1]
            for b in range(0, len(p), 20)
        ]
    )
    tag = signals
    domain = ["speech"] * len(p)
    if mode != "prior":
        k = 72 if mode == "new" else 8
        take = torch.cat(
            [
                torch.where((y >= a) & (y < b))[0][-72:]
                if mode == "new"
                else torch.where((y >= a) & (y < b))[0][:8]
                for a, b in [(0, 8), (8, 18), (18, 28)]
            ]
        )
        b = m.model.layers[19]
        heard = b.hearing(b.mlp, feat[take])[0]
        tag = compose(p[: len(take)], truth[: len(take)], heard)
        domain = ["speech"] * k + ["sound"] * k + ["music"] * k
    return [signals, signals, tag, signals], [
        colors(p),
        colors(truth),
        domain,
        [WORDS[j] for j in y[ix].tolist()],
    ]


@torch.no_grad()
def assess(m, change, out):
    outcomes = read(SITE / "guarded/effects.json")["rows"]
    data = []
    for mode in ["prior", "new", "independent"]:
        signals, truth = panel(m, mode)
        tasks = (
            [r for r in outcomes if (r["group"] == "new") == (mode == "new")]
            if mode != "independent"
            else [
                dict(task=i, question=q, group="independent")
                for i, group in enumerate(new_questions())
                for q in group
            ]
        )
        for r in tasks:
            j = r["task"]
            q = r["question"]
            gold = truth[j]
            baseline = utter(m, q, signals[j])
            with temporary(m, PARAM, change):
                new = utter(m, q, signals[j])
            if mode != "independent":
                need(
                    gold == r["truth"] and baseline == r["baseline"], "different anchor"
                )
            a = [x == t for x, t in zip(baseline, gold)]
            b = [x == t for x, t in zip(new, gold)]
            wins = [i for i in range(len(a)) if b[i] and not a[i]]
            losses = [i for i in range(len(a)) if a[i] and not b[i]]
            info = dict(
                group=r["group"],
                task=j,
                question=q,
                n=len(gold),
                before=sum(a),
                after=sum(b),
                wins=wins,
                losses=losses,
                kept=sum(b[i] for i in r.get("wins", [])),
                recovered=sum(b[i] for i in r.get("losses", [])),
                truth=gold,
                baseline=baseline,
                edited=new,
            )
            log(
                mode,
                j,
                info["before"],
                info["after"],
                info["kept"],
                info["recovered"],
                len(losses),
            )
            data.append(info)
        write(
            out / (mode + ".json"),
            [
                z
                for z in data
                if z["group"]
                in dict(
                    prior=["anchor", "prior", "failure"],
                    new=["new"],
                    independent=["independent"],
                )[mode]
            ],
        )
    summary = {}
    for group in ["prior", "new", "anchor", "failure", "independent"]:
        for j in range(4):
            rows = [z for z in data if z["group"] == group and z["task"] == j]
            if rows:
                summary[group + str(j)] = {
                    k: sum(len(z[k]) if type(z[k]) == list else z[k] for z in rows)
                    for k in [
                        "n",
                        "before",
                        "after",
                        "wins",
                        "losses",
                        "kept",
                        "recovered",
                    ]
                }
    write(
        out / "metrics.json",
        dict(
            results=summary,
            lock=sha(out / "lock.json"),
            eligible=all(not z["losses"] for z in data),
        ),
    )


def experiment(m, out):
    out.mkdir()
    change = fit(m, out)
    assess(m, change, out)


if __name__ == "__main__":
    experiment(load_sense(), Path(sys.argv[1]))
