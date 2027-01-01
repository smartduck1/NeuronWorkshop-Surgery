"""Fit a matrix in the 32-dimensional controller space, with protection and edit pressures learned from trajectories."""

import sys, struct, math
from pathlib import Path
from ink_native import InkSession, base, edit, keys
from live_rubric import reviewed
from wsp_q4_trace import check, read, sha, save
from wsp_chaintrace import digest
from safetensors.numpy import save as tensorbytes
from repair import loadrun, directions, confirm
from run_live import cohort
from collect import build_panel
from live_results import MODES, show, write_evidence
import numpy as np


class GateSession(InkSession):
    engine_path = "factor-build/src/inkling2/strata-inkling.exe"

    def inputs(self, item, spec, expected):
        cfg = self.path / "gates.cfg"
        store = self.path / "controller.bin"
        store.write_bytes(b"")
        with cfg.open("xb"):
            pass
        try:
            r = self.run(item, spec, "keys", limit=1)[0]
        finally:
            cfg.unlink(missing_ok=True)
        check(
            r["ids"] == expected["ids"][:1]
            and not r["free"]
            and r["prompt_ids"] == expected["prompt_ids"],
            "controller instrumentation changed output " + item["id"],
        )
        return read_inputs(store, r)


def read_inputs(store, r):
    header = struct.Struct("<iii")
    steps = {}
    with store.open("rb") as f:
        while raw := f.read(header.size):
            step, ip, n = header.unpack(raw)
            check(
                ip in (11, 17)
                and 0 <= step < len(r["ids"])
                and n == (len(r["prompt_ids"]) if step == 0 else 1),
                "controller identity",
            )
            x = np.frombuffer(f.read(n * 256), "<f4").reshape(n, 64)
            check(np.isfinite(x).all(), "nonfinite feature")
            steps.setdefault(step, []).append((ip, x))
    check(list(steps) == list(range(len(r["ids"]))), "step mismatch")
    layout = [j for j, x in steps[0]]
    check(
        layout in ([11, 17] * 2, [11, 17] * 3)
        and all([j for j, x in v] == layout for v in steps.values()),
        "controller layout " + str(layout),
    )
    return {
        layer: np.concatenate(
            [np.stack([x for j, x in v if j == layer], axis=1) for v in steps.values()],
            axis=0,
        )
        for layer in (11, 17)
    }


def match_b(b0, b1, a, positive, negative, weight=1.0, ridge=0.005, strength=1.0):
    """Ridge solution for transforming the shared A-projection into a B update.
    Targets can overlap. Report measured residuals on both sets, never claim exact preservation.
    """
    check(
        b0.shape == b1.shape and a.shape[0] == b0.shape[1] and a.shape[1] == 64,
        "incompatible controller",
    )
    check(weight > 0 and ridge > 0 and 0 < strength <= 2, "invalid solve")

    def project(groups):
        vals = []
        for x, w in groups:
            h = np.asarray(x, dtype=np.float64).reshape(-1, 64) @ a.T
            norm = np.linalg.norm(h, axis=1, keepdims=True)
            check(len(h) > 0 and w > 0 and np.isfinite(norm).all(), "invalid gate")
            vals.append(h / np.maximum(norm, 1e-9) * math.sqrt(w / len(h)))
        return np.vstack(vals)

    g, p = map(project, (positive, negative))
    boost = g.T @ g
    mat = boost + weight * (p.T @ p) + ridge * np.eye(a.shape[0])
    delta = b1.astype(float) - b0
    update = strength * delta @ np.linalg.solve(mat, boost).T
    out = (b0 + update).astype("<f4")
    check(np.isfinite(out).all(), "controller overflow")

    def rel(x, y):
        return float(np.linalg.norm(x) / max(1e-9, np.linalg.norm(y)))

    stats = dict(
        movement=rel(out - b0, b0),
        gain_error=rel((out - b1) @ g.T, delta @ g.T),
        leak=rel((out - b0) @ p.T, delta @ p.T),
    )
    return out, stats


def fit(weights, inputs, pins, tail, weight, ridge, strength):
    d = weights.left.copy()
    stats = {}
    for j, name in enumerate(keys):
        pos = []
        neg = []
        for k, (data, old, n) in inputs.items():
            x = data[11 if j < 2 else 17]
            # The last input token drives the next decision. Keep positions intact across both visits.
            y = x[max(0, n - tail) : n]
            (neg if old else pos).append((y, 8.0 if old and k in pins else 1.0))
        a = weights.left[name[:-1] + "A"]
        d[name], stats[name] = match_b(
            weights.left[name],
            weights.right[name],
            a,
            pos,
            neg,
            weight,
            ridge,
            strength,
        )
    weights.verify(d)
    return d, stats


def cases_and_sources(parents, study):
    plan = read(study / "plan.json")
    deck = {**plan["deck"], **plan["reserve"]}
    check(len(deck) == len(plan["deck"]) + len(plan["reserve"]), "duplicate case")
    baseline = loadrun(parents / "run")
    extra = loadrun(study / "run")
    refs = []
    for s, name in ((base, "base"), (edit, "donor")):
        phases = []
        for j, tag in enumerate(("parent", "repeat")):
            rows = [r for r in baseline if r["tag"] == tag and tuple(r["spec"]) == s]
            rows.extend(r for r in extra if r["tag"] == f"reserve.{name}.{j}")
            check(len(rows) == len(deck), "control coverage")
            phases.append({r["id"]: r for r in rows})
        refs.append(phases)
    return deck, refs


def select(b, deck, refs, dest):
    p, q = (z[0] for z in refs)
    forks = directions(deck, p, q)
    order = list(forks) + [
        k for k in deck if k not in forks and reviewed(deck[k], p[k])
    ]
    pins = {k for k in forks if forks[k][2]}
    inputs = {}
    for i, k in enumerate(order):
        old = reviewed(deck[k], p[k])
        spec, r = (base, p[k]) if old else (edit, q[k])
        inputs[k] = (b.inputs(deck[k], spec, r), old, len(r["prompt_ids"]))
        if i % 20 == 0:
            print("gate vectors", i, len(order), flush=True)
    book = []
    best = None
    chosen = None
    for i, params in enumerate(
        [
            (1, 0.04, 0.005, 1.0),
            (4, 0.05, 0.002, 1.0),
            (1, 0.12, 0.003, 1.2),
            (8, 0.08, 0.01, 1.2),
            (2, 0.025, 0.01, 0.9),
            (3, 0.20, 0.03, 1.4),
            (5, 0.08, 0.001, 1.6),
            (1, 0.03, 0.002, 1.4),
            (12, 0.035, 0.002, 1.0),
            (1, 0.4, 0.01, 1.5),
            (4, 0.16, 0.05, 0.75),
            (6, 0.04, 0.01, 1.1),
        ]
    ):
        d, metrics = fit(b.weights, inputs, pins, *params)
        candidate = dest / f"test-{i}.safetensors"
        rec = dict(
            index=i,
            params=params,
            stats=metrics,
            pinned=sorted(pins),
            tested=[],
            missing=[],
        )
        book.append(rec)
        if max(v["movement"] for v in metrics.values()) > 0.65:
            rec["rejected"] = "movement limit"
            continue
        with candidate.open("xb") as f:
            f.write(tensorbytes(d))
        rec["sha"] = sha(candidate)
        for k in list(dict.fromkeys([*forks, *sorted(pins), *order])):
            row = b.run(deck[k], candidate, f"control-fit.{i}")[0]
            if not reviewed(deck[k], row):
                rec["missing"].append(k)
            rec["tested"].append(k)
            prior = [n for n in rec["missing"] if inputs[n][1]]
            ranking = (len(prior), len(rec["missing"]))
            if best is not None and ranking >= best:
                break
        pins.update(n for n in rec["missing"] if inputs[n][1])
        print("selective", i, len(rec["tested"]), rec["missing"], flush=True)
        save(dest / f"fit-{i}.json", rec)
        if len(rec["tested"]) == len(order) and (best is None or ranking < best):
            best = ranking
            chosen = candidate
            if best == (0, 0):
                break
    check(chosen is not None, "no bounded candidate")
    artifact = dest / "proposal.safetensors"
    with artifact.open("xb") as f:
        f.write(chosen.read_bytes())
    check(sha(artifact) == sha(chosen), "stored weight drift")
    save(
        dest / "frozen.json",
        dict(sha=sha(artifact), search=book, selection=chosen.stem),
    )
    return artifact


def run(parents, study, holdout, dest):
    deck, refs = cases_and_sources(parents, study)
    hold = cohort(holdout)
    check(
        not set(hold) & set(deck)
        and not {r["prompt"] for r in hold.values()}
        & {r["prompt"] for r in deck.values()},
        "reserve overlap",
    )
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "plan.json",
        dict(deck=deck, reserve=hold, control=digest(refs), passes=2),
    )
    with GateSession(dest / "run") as b:
        pick = select(b, deck, refs, dest)
        print("frozen", sha(pick), flush=True)
        first = confirm(b, deck, dict(proposal=pick), "dev")
        print("development", first, flush=True)
        fresh = confirm(b, hold, dict(base=base, donor=edit, proposal=pick), "reserve")
        print("unseen", fresh, flush=True)
    save(
        dest / "summary.json",
        dict(dev=first, reserve=fresh, receipt=sha(dest / "run/complete.json")),
    )
    show(write_evidence(dest / "evidence.json.gz", evidence(parents, study, dest)))


def evidence(parents, study, dest):
    deck, refs = cases_and_sources(parents, study)
    data = read(dest / "plan.json")
    check(digest(refs) == data["control"] and data["deck"] == deck, "control drift")
    cfg = read(dest / "run/config.json")
    prior = read(parents / "run/config.json")
    check(
        all(
            cfg[k] == prior[k]
            for k in ("tokenizer", "clock", "parents", "reset", "base_size")
        ),
        "different control",
    )
    locked = read(dest / "frozen.json")
    check(sha(dest / "proposal.safetensors") == locked["sha"], "storage drift")
    trials = loadrun(dest / "run")

    def pair(tag):
        return [[r for r in trials if r["tag"] == tag + "." + str(j)] for j in (0, 1)]

    before = {
        k: [list(pass_.values()) for pass_ in group] for k, group in zip(MODES, refs)
    }
    before["proposal"] = pair("dev.proposal")
    after = {k: pair("reserve." + k) for k in MODES}
    from ink_native import InkWeights

    weights = InkWeights()
    masks = {
        k: weights.pack(v)[0]
        for k, v in zip(MODES, [base, edit, dest / "proposal.safetensors"])
    }
    for pool in (before, after):
        for k, group in pool.items():
            check(
                all(r["mask"] == masks[k] for phase in group for r in phase),
                "bad assignment",
            )
    context = digest([cfg["clock"], cfg["reset"], "greedy", 48])
    panels = {
        "development": build_panel("inkling", deck, before, cfg["tokenizer"], context),
        "holdout": build_panel(
            "inkling", data["reserve"], after, cfg["tokenizer"], context
        ),
    }
    source = dict(
        parents=cfg["parents"],
        proposal=locked["sha"],
        masks=masks,
        engines=[prior["engine"], cfg["engine"]],
        fit=locked["selection"],
        reference=[sha(z / "run/complete.json") for z in (parents, study, dest)],
    )
    return dict(
        model="inkling",
        version=1,
        source=source,
        panels=panels,
        causes=read(study / "causes.json"),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
