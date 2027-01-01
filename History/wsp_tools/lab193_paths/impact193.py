"""Estimate which physical edits need inspection. Never use a magnitude estimate as the sign of an improvement."""

from experiment193 import *
from dataclasses import asdict


@torch.no_grad()
def probe(r, edit):
    r.check()
    j = edit.layer
    k = VISITS.index(j)
    need(k != 8, "this probe does not cross the recurrent input boundary")
    layer = r.m.model.layers[j]
    old = layer.mlp.down_proj.weight
    replacement, _ = edit.value(r.m)
    w = old.detach().clone()
    w[edit.row, edit.column] = replacement
    try:
        layer.mlp.down_proj.weight = torch.nn.Parameter(w, requires_grad=False)
        before = r.base[hname(k - 1)]
        # Use the actual prefix including a possible branch at the previous visit.
        x = torch.cat([r.history[k - 1][:, :-1], before[:, None]], 1)
        h = layer(x, **r.kw[k])
        h = apply_at(r.w, dict(r.base), r.parent, k, h)
        delta = (h[:, -1] - r.base[hname(k)]).float()
        return [
            float(delta.norm(dim=1).mean()),
            float((delta != 0).float().mean()),
            float((delta.norm(dim=1) > 0).float().mean()),
        ]
    finally:
        layer.mlp.down_proj.weight = old


def train(records):
    table = {}
    for j in sorted(set(t["layer"] for t in records)):
        cases = [t for t in records if t["layer"] == j]
        a = np.array([t["probe"] for t in cases])
        b = np.array([t["actual"] for t in cases])
        # Log-scale first-visit measurements and a layer-specific prior.
        x = np.log(a + 1.0e-7)
        mu = x.mean(0)
        sd = x.std(0).clip(0.01)
        x = (x - mu) / sd
        coef = np.linalg.solve(x.T @ x + 4 * np.eye(3), x.T @ (b - b.mean()))
        table[str(j)] = dict(
            mean=b.mean().item(),
            mu=mu.tolist(),
            sd=sd.tolist(),
            coef=coef.tolist(),
            maximum=b.max().item(),
        )
    return table


def forecast(table, j, local):
    need(str(j) in table, "weight layer not calibrated")
    w = table[str(j)]
    x = (np.log(np.array(local) + 1e-7) - w["mu"]) / w["sd"]
    return float(np.clip(w["mean"] + x @ w["coef"], 0.0, w["maximum"] * 1.5))


def audit(out):
    out.mkdir()
    m = load_joint(VOICE)
    w = load_file(ROOT / "routes.safetensors", device="cuda")
    f = load_file(ROOT / "features.safetensors", device="cuda")
    d = np.load(ROOT / "photos.npz")
    records = read(ROOT / "checks/branches.json")
    parent = parse(records["rows"][0]["program"])

    def tape(ix):
        return Replay(m, w, {k: v[ix] for k, v in f.items()}, parent)

    r = tape(records["indices"])
    fit = []
    for item in records["edits"]:
        e = WeightEdit(**{k: item[k] for k in ("layer", "row", "column", "delta")})
        fit.append(dict(**asdict(e), probe=probe(r, e), actual=item["actual_rms"]))
    table = train(fit)
    write(
        out / "fit.json",
        dict(host=m.digest, training=fit, model=table, parent=name(parent)),
    )
    rng = random.Random(1947123)
    edits = [
        WeightEdit(
            j,
            rng.randrange(2560),
            rng.randrange(7168),
            rng.choice([-0.16, -0.08, 0.04, 0.12, 0.2]),
        )
        for _ in range(12)
        for j in [13, 29, 34]
    ]
    ix = np.random.default_rng(1919).permutation(
        np.setdiff1d(np.flatnonzero(d["split"] == 2), records["indices"])
    )[:16]
    r = tape(ix)
    r.calibrate([], physical=[13, 29, 34])
    t = tick()
    probes = [probe(r, e) for e in edits]
    forecasted = [forecast(table, e.layer, p) for e, p in zip(edits, probes)]
    end = tick()
    raw = [float((r.predict_weight(e) - r.z).square().mean().sqrt()) for e in edits]
    rows = []
    write(
        out / "locked.json",
        dict(
            indices=ix.tolist(),
            edits=[asdict(e) for e in edits],
            impact=forecasted,
            linear=raw,
        ),
    )
    start = tick()
    for i, e in enumerate(edits):
        s, z, n, check = r.surgery(e, parent)
        rows.append(
            dict(
                **asdict(e),
                measured=float((z - r.z).square().mean().sqrt()),
                impact=forecasted[i],
                prior=table[str(e.layer)]["mean"],
                linear=raw[i],
                **check,
            )
        )
    total = tick() - start

    def assess(rows, method):
        a = np.array([x["measured"] for x in rows])
        b = np.array([x[method] for x in rows])
        return dict(
            rho=float(spearmanr(a, b).statistic) if np.ptp(b) > 0 else None,
            mae=float(np.abs(a - b).mean()),
            common5=len(set(a.argsort()[-5:]) & set(b.argsort()[-5:])),
        )

    stats = {key: assess(rows, key) for key in ["linear", "prior", "impact"]}
    local = {
        j: assess([x for x in rows if x["layer"] == j], "impact") for j in [13, 29, 34]
    }
    log("prediction", stats, "by layer", local)
    write(
        out / "impact.json",
        dict(
            forecast_seconds=end - t,
            measured_seconds_including_full=total,
            summary=stats,
            by_layer=local,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
