"""Fit only the Qwen coda LoRA input factors to teacher actions on the gained prompts.
The solver operates on normalized feature rows, never token IDs or gold strings.
"""

import sys, os
from pathlib import Path
from wsp_follow import pairs
from wsp_math_review import reviewed
import numpy as np
from repair import directions, causal, confirm
from wsp_q4_trace import check, save, sha
from q_native import QSession, packed, rounded, read
from wsp_chaintrace import digest


class FitRejected(ValueError):
    """A local proposal cannot be represented within the stored movement bound."""


def unit(x):
    x = np.asarray(x, np.float64)
    check(x.ndim == 2 and len(x) > 0 and np.isfinite(x).all(), "invalid features")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def fit_factor(a, b, c, d, p, g, *, strength=1.0, ridge=0.00003, quantize=rounded):
    """Rank stays fixed. Fit A alone using B's column space and the nullspace of protected keys."""
    a, b, c, d = [np.asarray(t, np.float64) for t in (a, b, c, d)]
    p, g = unit(p), unit(g)
    check(
        all(np.isfinite(t).all() for t in (a, b, c, d))
        and 0 < strength <= 2
        and ridge > 0,
        "invalid parameters",
    )
    # Solve in float64. Drop directions indistinguishable from the protected span.
    _, s, vt = np.linalg.svd(p, full_matrices=False)
    basis = vt[s > max(s[0] * 1e-5, 1e-8)]
    residual = g - (g @ basis.T) @ basis
    u, r, v = np.linalg.svd(residual, full_matrices=False)
    if r[0] <= 1e-5:
        raise FitRejected("gain lies in protected span")
    goal = d @ (c @ g.T)
    latent = np.linalg.lstsq(b, goal, rcond=1e-5)[0]
    update = ((latent - a @ g.T) @ u * (r / (r * r + ridge))) @ v
    # Measure the actual rounded factors, including leakage into the protected span.
    raw = a + strength * update
    cooked = np.asarray(quantize(raw), np.float64)

    def norm(x):
        return float(np.linalg.norm(x))

    def ratio(x, y):
        return norm(x) / max(1e-12, norm(y))

    def metrics(z):
        return dict(
            protected=ratio(b @ ((z - a) @ p.T), b @ (a @ p.T)),
            remaining=ratio(b @ (z @ g.T) - goal, b @ (a @ g.T) - goal),
            movement=ratio(z - a, a),
        )

    stats = dict(
        keys=[len(p), len(g)],
        protected_rank=len(basis),
        gain_rank=int(np.sum(r > 1e-4)),
        ideal=metrics(raw),
        stored=metrics(cooked),
    )
    if not (np.isfinite(cooked).all() and stats["stored"]["movement"] < 2):
        raise FitRejected("excessive operator movement")
    return cooked.astype("<f4"), stats


def gather(b, deck, p, q, left, right):
    forks = directions(deck, p, q)
    data = {}
    wins = [k for k in deck if reviewed(deck[k], p[k])]
    order = list(forks) + [k for k in wins if k not in forks]
    for i, k in enumerate(order):
        old = k in wins
        ref = p[k] if old else q[k]
        live, x = b.run(
            deck[k],
            left if old else right,
            "input." + ("base" if old else "donor"),
            collect=True,
        )
        check(
            live["ids"] == ref["ids"]
            and live["stop"] == ref["stop"]
            and live["prompt_ids"] == ref["prompt_ids"],
            "parent replay mismatch " + k,
        )
        data[k] = dict(x=x, old=old, prompt=len(ref["prompt_ids"]), n=len(ref["ids"]))
        if i < 6 or i % 10 == 0:
            print("vectors", i, k, len(next(iter(x.values()))), flush=True)
    return data


def fit(weights, data, *, tail=3, protect=0, ridge=0.00003, strength=1.0, pin=()):
    result = {}
    metrics = {}
    for k, (a, b) in weights.old.items():
        c, d = weights.new[k]
        old = []
        new = []
        for key, z in data.items():
            x = z["x"][k]
            length = (0 if key in pin else protect) if z["old"] else tail
            (old if z["old"] else new).append(
                x[max(0, z["prompt"] - length) :] if length else x
            )
        aa, stats = fit_factor(
            a, b, c, d, np.vstack(old), np.vstack(new), strength=strength, ridge=ridge
        )
        result[k] = (aa, b)
        metrics[k] = stats
    return result, metrics


def search(b, deck, p, q, data, dest, displaced=()):
    forks = directions(deck, p, q)
    goals = [k for k in forks if not forks[k][-1]]
    losses = [k for k in forks if forks[k][-1]]
    shared = [k for k in data if k not in forks]
    checks = goals + losses
    # Keep feedback on shared cases separate from the unseen reserve.
    book = []
    winner = None
    best = None
    protected = set(losses) | set(displaced)
    check(
        protected.issubset(data) and all(data[k]["old"] for k in protected),
        "invalid protection history",
    )
    controls = [] if displaced else [(4, 1, 0.00005, 1.0), (16, 1, 0.00012, 1.0)]
    for i, params in enumerate(
        controls
        + [
            (6, 1, 0.0001, 1.2),
            (16, 1, 0.00012, 1.0),
            (8, 1, 0.00003, 1.3),
            (12, 2, 0.00015, 1.15),
            (18, 1, 0.0001, 1.25),
            (5, 1, 0.00005, 1.45),
            (8, 4, 0.00005, 1.2),
            (16, 3, 0.0003, 1.4),
            (24, 2, 0.0008, 1.05),
            (6, 2, 0.0004, 1.0),
            (7, 1, 0.0001, 0.96),
            (4, 1, 0.0001, 1.6),
        ]
    ):
        tail, protect, ridge, strength = params
        pins = sorted(protected)
        try:
            ops, metrics = fit(
                b.weights,
                data,
                tail=tail,
                protect=protect,
                ridge=ridge,
                strength=strength,
                pin=pins,
            )
        except FitRejected as exc:
            row = dict(
                index=i,
                params=params,
                missing=[],
                tested=[],
                pinned=pins,
                rejected=str(exc),
            )
            save(dest / f"fit-{i}.json", row)
            book.append(row)
            print("rejected fit", i, str(exc), flush=True)
            continue
        spec = packed(ops)
        misses = []
        tested = []

        def probe(k):
            r = b.run(deck[k], spec, f"fit.{i}")[0]
            if not reviewed(deck[k], r):
                misses.append(k)
            tested.append(k)

        priority = list(dict.fromkeys([*checks, *pins, *shared]))
        for k in priority:
            probe(k)
            if (
                best
                and len(misses) >= best[0]
                and sum(v not in goals for v in misses) >= best[1]
            ):
                break
        protected.update(k for k in misses if data[k]["old"])
        rec = dict(
            index=i,
            pinned=pins,
            params=params,
            stats=metrics,
            profile=spec[0],
            missing=misses,
            tested=tested,
        )
        save(dest / f"fit-{i}.json", rec)
        book.append(rec)
        print("fit", i, len(tested), misses, flush=True)
        if len(tested) == len(data):
            score = (
                len(misses),
                sum(k not in goals for k in misses),
                sum(v["stored"]["movement"] for v in metrics.values()),
            )
            if best is None or score < best:
                winner = (rec, ops)
                best = score
            if not misses:
                break
    check(winner is not None, "no complete screen")
    rec, ops = winner
    artifact = dest / "proposal.safetensors"
    key = b.weights.persist(ops, artifact)
    save(
        dest / "frozen.json",
        dict(profile=rec["profile"], sha=key, selection=rec["index"], search=book),
    )
    print("frozen", rec["index"], rec["missing"], flush=True)
    return b.weights.load(artifact)


def run(dest, previous=None):
    past = Path(os.environ["CHAIN_POOL"]).parent / "lab189_chain/evidence"
    deck, p, q = pairs(past / "confirmation")
    hold = read(past / "follow/plan.json")["new"]
    hold = {"reserve." + k: dict(x, id="reserve." + k) for k, x in hold.items()}
    check(
        len({v["prompt"] for v in [*deck.values(), *hold.values()]})
        == len(deck) + len(hold)
        and not set(deck) & set(hold),
        "reserve overlap",
    )
    displaced = []
    audit = []
    if previous is not None:
        prev = read(previous / "plan.json")
        check(
            prev["deck"] == deck and prev["prior"] == digest([p, q]), "unmatched prior"
        )
        for path in sorted(previous.glob("fit-*.json")):
            row = read(path)
            audit.append(dict(file=path.name, sha=sha(path)))
            displaced += [k for k in row["missing"] if reviewed(deck[k], p[k])]
        displaced = sorted(set(displaced))
    dest.mkdir(exist_ok=False)
    save(
        dest / "plan.json",
        dict(
            deck=deck,
            reserve=hold,
            prior=digest([p, q]),
            passes=2,
            screen_hints=audit,
            displaced=displaced,
        ),
    )
    with QSession(dest / "run") as b:
        left, right = packed(b.weights.old), packed(b.weights.new)
        data = gather(b, deck, p, q, left, right)
        save(dest / "causes.json", causal(b, deck, p, q, left, right, False))
        pick = search(b, deck, p, q, data, dest, displaced)
        # Independent checkpoint replay already covers all 100 parents once. Require a matching second observation.
        for i, k in enumerate(reversed(deck)):
            for name, spec, prior in [("base", left, p), ("donor", right, q)]:
                r = b.run(deck[k], spec, "dev." + name + ".1")[0]
                check(
                    r["ids"] == prior[k]["ids"]
                    and r["stop"] == prior[k]["stop"]
                    and r["prompt_ids"] == prior[k]["prompt_ids"],
                    "parent drift " + k,
                )
            if i % 20 == 0:
                print("parent replay", i, flush=True)
        dev = confirm(b, deck, {"proposal": pick}, "dev")
        print("dev", dev, flush=True)
        reserve = confirm(
            b, hold, {"base": left, "donor": right, "proposal": pick}, "reserve"
        )
        print("reserve", reserve, flush=True)
    save(
        dest / "summary.json",
        dict(dev=dev, reserve=reserve, receipt=sha(dest / "run/complete.json")),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
