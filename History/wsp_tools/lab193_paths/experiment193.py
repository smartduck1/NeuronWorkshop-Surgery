"""Search on validation inputs. Check held-out proposals and compare predictions with full native-host executions."""

from paths193 import *
import itertools, random
from scipy.stats import spearmanr

PORTS = ["h33", "h39", "h43", "h47", "h51", "h53", "h54", "h55", TERMINAL]


def score(z, labels):
    p = torch.softmax(z.float() / 6.0, -1)
    t = F.one_hot(labels, 10).float()
    brier = (p - t).square().sum(-1).mean(-1)
    matches = (z.argmax(-1) == labels).float().mean(-1)
    return torch.stack([matches - 0.25 * brier, matches, brier], dim=-1)


def name(E):
    return ",".join(e.id for e in E) or "parent"


def parse(s):
    return [Edge.parse(k) for k in s.split(",")] if s != "parent" else []


def view(z, y):
    r = score(z, y)
    return dict(
        utility=float(r[0]),
        accuracy=float(r[1]),
        brier=float(r[2]),
        correct=int((z.argmax(1) == y).sum()),
    )


def record(r, E, z, y, f, base, **info):
    pred = z.argmax(-1)
    ok = pred == y
    return dict(
        program=name(E),
        **view(z, y),
        wins=torch.where(ok & ~base)[0].tolist(),
        losses=torch.where(base & ~ok)[0].tolist(),
        pred=pred.tolist(),
        **info,
    )


def programs(w):
    sources = sorted(key[:-2] for key in w if key.endswith(".A"))
    roots = [
        (a, b) for b in PORTS for a in sources if index(a) < index(b) and a != "h55"
    ]
    singles = [
        [Edge(a, b, g)] for a, b in roots for g in [-0.12, 0.035, 0.10, 0.22, 0.45]
    ]
    rng = random.Random(883)
    combos = []
    for _ in range(360):
        a, b = rng.sample(roots, 2)
        combos.append(
            [
                Edge(*a, rng.choice([0.05, 0.14, 0.27])),
                Edge(*b, rng.choice([-0.1, 0.09, 0.24])),
            ]
        )
    return singles + combos


def extract(m, w, f, data, split, n=None):
    sel = np.flatnonzero(data["split"] == split)
    if n is not None:
        sel = np.random.default_rng(773).permutation(sel)[:n]
    x = {k: v[sel] for k, v in f.items()}
    return Replay(m, w, x), torch.tensor(data["label"][sel], device="cuda"), sel


def ranking(r, y, ps):
    t = tick()
    error = r.calibrate(PORTS)
    c = tick()
    forecast, risk = r.predict(ps)
    metrics = score(forecast, y).cpu().numpy()
    d = tick()
    need(np.isfinite(metrics).all(), "invalid predictions")
    return (
        forecast,
        metrics,
        risk,
        dict(calibration_s=c - t, forecast_s=d - c, replay_error=error),
    )


def run(m, w, f, data, out):
    ps = programs(w)
    start = tick()
    r, y, idx = extract(m, w, f, data, 1)
    t = tick()
    log("baseline", view(r.z, y), "tape", t - start)
    forecast, measures, risk, bench = ranking(r, y, ps)
    log("forecast", bench, len(ps))
    ordered = sorted(range(len(ps)), key=lambda k: -measures[k, 0])
    candidates = []
    pairs = set()
    for i in ordered:
        k = tuple(e.target for e in ps[i])
        if risk[i] > 0.65 or k in pairs:
            continue
        pairs.add(k)
        candidates.append(i)
        if len(candidates) == 14:
            break
    for i in ordered:
        if risk[i] <= 0.65 and i not in candidates:
            candidates.append(i)
        if len(candidates) >= 21:
            break
    # Include an equal-gain direct donor comparator and the best single late connection.
    for e in ["eye>answer@0.45", "p21>answer@0.45", "v17>answer@0.45"]:
        i = next(k for k, p in enumerate(ps) if name(p) == e)
        if i not in candidates:
            candidates.append(i)
    header = dict(
        model=m.digest,
        case_indices=idx.tolist(),
        cache_seconds=t - start,
        bench=bench,
        parent=view(r.z, y),
        forecast=[
            dict(
                program=name(p),
                utility=float(v[0]),
                accuracy=float(v[1]),
                brier=float(v[2]),
                risk=q,
                review=q > 0.65 or len(p) > 1,
            )
            for p, v, q in zip(ps, measures, risk)
        ],
    )
    write(out / "forecast.json", header)
    good = r.z.argmax(-1) == y
    trials = []
    for i in candidates:
        e = ps[i]
        t = tick()
        s, z, count = r.replay(e)
        elapsed = tick() - t
        item = record(
            r,
            e,
            z,
            y,
            None,
            good,
            executed=count,
            seconds=elapsed,
            forecast=header["forecast"][i],
            cascade=r.cascade(s),
        )
        trials.append(item)
        log(
            "candidate",
            name(e),
            item["correct"],
            len(item["losses"]),
            round(item["utility"], 4),
        )
    # A challenger can be tested even when it fails the promotion gate.
    best = max(
        trials,
        key=lambda a: (a["utility"] - 0.002 * len(a["losses"]), -len(a["losses"])),
    )
    challenger = parse(best["program"])
    write(
        out / "validation.json",
        dict(parent=header["parent"], trials=trials, challenger=best["program"]),
    )
    del forecast, r
    torch.cuda.empty_cache()
    # Independent panel. Select audit programs by fixed indices before consulting audit labels.
    rng = random.Random(4401)
    group = []
    for target in PORTS:
        choices = [e for e in ps if len(e) == 1 and e[0].target == target]
        group.extend(rng.sample(choices, 3))
    group.extend(rng.sample([e for e in ps if len(e) > 1], 9))
    group += [
        challenger,
        parse("p21>h33@0.1,h39>h54@0.14"),
        parse("h07>h47@-0.12"),
        parse("v11>answer@0.22"),
    ]
    r, y, idx = extract(m, w, f, data, 2)
    pred, value, danger, elapsed = ranking(r, y, group)
    good = r.z.argmax(-1) == y
    compare = []
    for i, e in enumerate(group):
        t = tick()
        a, b, count = r.replay(e)
        c = tick()
        u, v = r.full(e)
        d = tick()
        # Check every saved output on the changed forward path, including both recurrent visits.
        drift = max(float((a[k] - u[k]).abs().max()) for k in u)
        diff = float((v - b).abs().max())
        need(max(drift, diff) < 1e-4, "inexact incremental replay")
        compare.append(
            record(
                r,
                e,
                v,
                y,
                None,
                good,
                executed=count,
                incremental_s=c - t,
                full_s=d - c,
                peak_activation_error=drift,
                peak_logit_error=diff,
                forecast=view(pred[i], y),
                correct_guess=int((pred[i].argmax(-1) == v.argmax(-1)).sum()),
                risk=danger[i],
            )
        )
        if i % 8 == 0:
            log("proof", i, diff, round(d - c, 3))
    actual = np.array([rec["utility"] for rec in compare])
    base = view(r.z, y)
    order = np.argsort(-value[:, 0])
    gt = np.argsort(-actual)
    costs = {k: sum(q[k] for q in compare) for k in ["full_s", "incremental_s"]}
    scores = dict(
        spearman=float(spearmanr(value[:, 0], actual).statistic),
        mae=float(np.abs(value[:, 0] - actual).mean()),
        top5_overlap=len(set(order[:5]) & set(gt[:5])),
        missed_best_regret=float(actual[gt[0]] - actual[order[0]]),
        direction_hits=int(
            ((value[:, 0] > base["utility"]) == (actual > base["utility"])).sum()
        ),
        best_recall_at_5=bool(gt[0] in order[:5]),
        activation_error=max(q["peak_activation_error"] for q in compare),
        logit_error=max(q["peak_logit_error"] for q in compare),
        **costs,
        **elapsed,
    )
    log("evaluation", scores)
    write(
        out / "benchmark.json",
        dict(summary=scores, indices=idx.tolist(), parent=base, rows=compare),
    )
    s, z, _ = r.replay(challenger)
    audit = record(r, challenger, z, y, None, good, cascade=r.cascade(s))
    write(out / "audit.json", audit)
    del pred, r
    torch.cuda.empty_cache()
    # The only decision evaluated on the official test set is the previously selected challenger.
    results = []
    baselines = []
    allpred = []
    true = []
    original = []
    outside = []
    for sel in np.array_split(np.flatnonzero(data["split"] == 3), 5):
        batch = {k: v[sel] for k, v in f.items()}
        run = Replay(m, w, batch)
        orig = tokens_all(m, w, run.base)
        s, z = run.full(challenger)
        final = tokens_all(m, w, s)
        answers = torch.tensor(data["label"][sel], device="cuda")
        results.append(z)
        baselines.append(run.z)
        true.append(answers)
        allpred.append(final)
        original.append(orig)
        del run
    z, b, y, allpred, original = map(
        torch.cat, [results, baselines, true, allpred, original]
    )
    parent = view(b, y)
    ids = w["ids"]
    report = record(None, challenger, z, y, None, b.argmax(-1) == y)
    report.update(
        parent=parent,
        n=len(y),
        tokens=allpred.tolist(),
        base_tokens=original.tolist(),
        token_ids=ids.tolist(),
        full_correct=int((allpred == ids[y]).sum()),
        parent_full_correct=int((original == ids[y]).sum()),
        outside=int((~torch.isin(allpred, ids)).sum()),
        label=y.tolist(),
        promoted=False,
    )
    write(out / "sealed.json", report)
    log(
        "reserve",
        parent["correct"],
        report["correct"],
        "full",
        report["parent_full_correct"],
        report["full_correct"],
        "wins",
        len(report["wins"]),
        "losses",
        len(report["losses"]),
    )


def main(folder, panel, features, routes, out):
    with safe_open(routes, framework="pt") as meta:
        need(
            meta.metadata()["host"] == read(folder / "experiment.json")["model"]
            and meta.metadata()["features"] == sha(features)
            and meta.metadata()["panel"] == sha(panel),
            "calibration mismatch",
        )
    out.mkdir()
    m = load_joint(folder)
    w = load_file(routes, device="cuda")
    f = load_file(features, device="cuda")
    run(m, w, f, np.load(panel), out)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
