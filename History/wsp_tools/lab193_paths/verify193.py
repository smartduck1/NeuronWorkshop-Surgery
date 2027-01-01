"""Cross-loop, changed-connection and real parameter tests. Never promote a branch."""

from experiment193 import *
from dataclasses import asdict


def compare(r, e):
    s, z, count = r.replay(e)
    a, b = r.full(e)
    return dict(
        program=name(e),
        parent=name(r.parent),
        executed=count,
        **parity(s, z, a, b),
        cascade=r.cascade(s),
    )


def verify(m, w, f, d, out):
    rows = []
    ix = np.random.default_rng(1903).permutation(np.flatnonzero(d["split"] == 2))[:16]
    x = {k: v[ix] for k, v in f.items()}
    parent = parse("h03>h07@0.12,h07>h13@0.04,h19>h47@0.1")
    r = Replay(m, w, x)
    rows.append(compare(r, parent))
    rows.append(compare(r, parse("p11>h00@0.06,h07>h28@0.1,h19>h33@0.09")))
    r = Replay(m, w, x, parent)
    for child in [
        [],
        parent,
        parent[:1],
        parent[:2],
        parent + parse("h39>h54@0.14"),
        parent + parse("p23>answer@0.35"),
    ]:
        rows.append(compare(r, child))
    log("branches", len(rows))
    edits = []
    t = tick()
    r.calibrate(["h07", "h13", "h47"], physical=[13, 29, 34])
    gradtime = tick() - t
    rng = random.Random(193)
    suite = [
        WeightEdit(
            j,
            rng.randrange(2560),
            rng.randrange(7168),
            rng.choice([-0.16, -0.08, 0.04, 0.12, 0.2]),
        )
        for _ in range(12)
        for j in [13, 29, 34]
    ]
    t = tick()
    forecasts = [r.predict_weight(edit) for edit in suite]
    elapsed = tick() - t
    for i, (edit, p) in enumerate(zip(suite, forecasts)):
        t = tick()
        s, z, n, proof = r.surgery(edit, parent)
        diff = z - r.z
        guess = p - r.z
        edits.append(
            dict(
                **asdict(edit),
                executed=n,
                seconds=tick() - t,
                **proof,
                actual_rms=float(diff.square().mean().sqrt()),
                forecast_rms=float(guess.square().mean().sqrt()),
                cosine=float(
                    F.cosine_similarity(guess.flatten(), diff.flatten(), dim=0)
                ),
                first=next(
                    (row["port"] for row in r.cascade(s) if row["changed"]), None
                ),
                cascade=r.cascade(s) if i < 3 else None,
            )
        )
        if i % 9 == 0:
            log("weight", i, edits[-1]["cosine"])
    proof = compare(r, parent)
    need(all(row["changed"] == 0 for row in proof["cascade"]), "failed to restore base")
    a = np.array([e["actual_rms"] for e in edits])
    b = np.array([e["forecast_rms"] for e in edits])
    summary = dict(
        calibration_s=gradtime,
        forecast_s=elapsed,
        spearman=float(spearmanr(a, b).statistic),
        median_cosine=float(np.median([e["cosine"] for e in edits])),
        top5_intersection=len(set(a.argsort()[-5:]) & set(b.argsort()[-5:])),
        restored=True,
    )
    log("single-weight forecasts", summary)
    write(
        out / "branches.json",
        dict(rows=rows, summary=summary, edits=edits, indices=ix.tolist()),
    )
    # Reject stale caches, including a same-shape parameter change.
    old = m.model.layers[13].mlp.down_proj.weight
    try:
        m.model.layers[13].mlp.down_proj.weight = torch.nn.Parameter(
            old.detach().clone(), requires_grad=False
        )
        try:
            r.replay(parent)
        except ValueError as err:
            need("stale" in str(err), "wrong rejection")
        else:
            raise AssertionError("parameter replacement undetected")
    finally:
        m.model.layers[13].mlp.down_proj.weight = old
    r.source["eye"].zero_()
    try:
        r.replay(parent)
    except ValueError as err:
        need("stale" in str(err), "wrong rejection")
    else:
        raise AssertionError("input mutation undetected")
    log("stale guards passed")
    # Matched ridge competitors, without any host or answer branch.
    sel = np.flatnonzero(d["split"] == 3)
    y = torch.tensor(d["label"][sel], device="cuda")
    controls = {}
    for p in ["eye", "p21", "h55"]:
        if p == "h55":
            continue
        scores = F.normalize(f[p][sel].float() - w[p + ".center"]) @ w[p + ".A"]
        controls[p] = dict(
            correct=int((scores.argmax(-1) == y).sum()), pred=scores.argmax(-1).tolist()
        )
    write(out / "controls.json", controls)
    log("CLIP ridge controls", [(p, a["correct"]) for p, a in controls.items()])
    from paint193 import render, save_image

    painter = load_file(ROOT / "paint/paint.safetensors", device="cuda")
    with torch.no_grad():
        a = language(m, SHAPES)
        b = language(m, COLORS)
        need(
            torch.equal(a, painter["text_shape"])
            and torch.equal(b, painter["text_color"]),
            "host capture not reproducible",
        )
        pairs = read(ROOT / "paint/evidence.json")["reserved"]
        t, u = torch.tensor(pairs).T
        result = render(painter, a[t], b[u])
        grid = (
            result.reshape(4, 6, 3, 128, 128)
            .permute(2, 0, 3, 1, 4)
            .reshape(3, 512, 768)
        )
        save_image(grid, out / "regenerated.png")
        need(
            sha(out / "regenerated.png") == sha(ROOT / "paint/product.png"),
            "live pixels differ",
        )
    write(
        out / "checks.json",
        dict(
            host=m.digest,
            stale_parameters=True,
            stale_features=True,
            live=sha(out / "regenerated.png"),
        ),
    )
    log("live pixels verified")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    verify(
        load_joint(VOICE),
        load_file(ROOT / "routes.safetensors", device="cuda"),
        load_file(ROOT / "features.safetensors", device="cuda"),
        np.load(ROOT / "photos.npz"),
        out,
    )
