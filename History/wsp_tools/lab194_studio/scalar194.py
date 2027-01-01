"""Forecast the RMS change of ten photo logits. All estimates are frozen before testing on separate cases."""

from base194 import *
from model193 import *
from experiment193 import parse
from impact193 import probe, forecast
from scipy.stats import spearmanr
from dataclasses import asdict
import random


def evaluate(r, edits, verify=False):
    values = []
    trace = []
    for i, e in enumerate(edits):
        s, z, n, check = r.surgery(e, r.parent, verify)
        diff = (z - r.z).square().mean(1)
        values.append(diff)
        trace.append(
            dict(visits=n, proof=check, flips=int((z.argmax(1) != r.z.argmax(1)).sum()))
        )
    return torch.stack(values).cpu().numpy(), trace


def estimate(r, edits):
    t = tick()
    v, _ = evaluate(r, edits)
    return v.mean(1) ** 0.5, tick() - t


def metrics(a, b):
    a = np.array(a)
    b = np.array(b)

    def rho(x, y):
        return (
            None
            if np.ptp(x) == 0 or np.ptp(y) == 0
            else float(spearmanr(x, y).statistic)
        )

    by_layer = [rho(a[k::3], b[k::3]) for k in range(3)]
    return dict(
        rho=rho(a, b),
        within=by_layer,
        mae=float(abs(a - b).mean()),
        top10=len(set(a.argsort()[-10:]) & set(b.argsort()[-10:])),
    )


def run(out):
    out.mkdir()
    rng = random.Random(19419)
    edits = [
        WeightEdit(
            j,
            rng.randrange(2560),
            rng.randrange(7168),
            rng.choice([-0.16, -0.08, 0.04, 0.12, 0.2]),
        )
        for _ in range(24)
        for j in [13, 29, 34]
    ]
    m = load_sight(MODEL)
    old = read(PRE / "impact/fit.json")
    # Keep the prior study's activation branch, feature scale and numerical precision.
    parent = parse(old["parent"])
    w = load_file(PRE / "routes.safetensors", device="cuda")
    f = load_file(PRE / "features.safetensors", device="cuda")
    pool = np.flatnonzero(np.load(PRE / "photos.npz")["split"] == 2)
    exclude = (
        read(PRE / "checks/branches.json")["indices"]
        + read(PRE / "impact/locked.json")["indices"]
    )
    ix = np.random.default_rng(7194).permutation(np.setdiff1d(pool, exclude))
    need(len(ix) >= 96, "sample overlap")

    def make(indices):
        return Replay(m, w, {k: v[indices] for k, v in f.items()}, parent)

    t = tick()
    r = make(ix[:16])
    setup = tick() - t
    point = r.calibrate([], physical=[13, 29, 34])
    naive = [float((r.predict_weight(e) - r.z).square().mean().sqrt()) for e in edits]
    prior = [old["model"][str(e.layer)]["mean"] for e in edits]
    local = [forecast(old["model"], e.layer, probe(r, e)) for e in edits]
    tiny, seconds = estimate(r, edits)
    log("first probes", seconds)
    # Estimate early rounding noise by paired sampling and compare a wider panel.
    extra = make(ix[16:32])
    small, time2 = estimate(extra, edits)
    wider = np.sqrt((tiny**2 + small**2) / 2)
    preds = dict(
        prior=prior,
        local=local,
        linear=naive,
        probe16=tiny.tolist(),
        probe32=wider.tolist(),
    )
    write(
        out / "locked.json",
        dict(
            edits=[asdict(e) for e in edits],
            forecast=preds,
            probe=ix[:32].tolist(),
            test=ix[32:96].tolist(),
            model=m.digest,
            program=old["parent"],
            setup=setup,
            seconds=seconds,
            second=time2,
        ),
    )
    del r, extra
    hold = make(ix[32:96])
    truth = []
    parities = []
    t = tick()
    for i, e in enumerate(edits):
        s, z, n, check = hold.surgery(e, parent, False)
        truth.append(float((z - hold.z).square().mean().sqrt()))
    elapsed = tick() - t
    # Separate verification to avoid leaking full-call cost into replay timings.
    for e in edits:
        _, _, _, proof = hold.surgery(e, parent, True)
        parities.append(proof)
    stats = {k: metrics(v, truth) for k, v in preds.items()}
    write(
        out / "summary.json",
        dict(
            locked=sha(out / "locked.json"),
            stats=stats,
            observed=truth,
            seconds=elapsed,
            parity=parities,
        ),
    )
    log("holdouts", elapsed, stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
