"""Two-step search. Learn target-specific writes in the host's own coordinates. No direct writes to the answer."""

from experiment193 import *
from safetensors import safe_open

DEEP = ["h07", "h19", "h33", "h39", "h47"]


def native_weights(data, file):
    need(not file.exists(), "immutable weights")
    w = load_file(ROOT / "routes.safetensors", device="cuda")
    with safe_open(ROOT / "routes.safetensors", framework="pt") as base:
        meta = base.metadata()
    need(meta["panel"] == sha(ROOT / "photos.npz"), "wrong data split")
    ix = data["split"] == 0
    y = torch.tensor(data["label"][ix], device="cuda")
    truth = F.one_hot(y, 10).float()
    with safe_open(ROOT / "host.safetensors", framework="pt") as f:
        need(
            f.metadata()["host"] == meta["host"]
            and f.metadata()["features"] == meta["features"],
            "source mismatch",
        )
        for k in DEEP:
            h = f.get_tensor(k)[ix].cuda().float()
            # Each direction is a training centroid displacement, scaled for this particular site.
            w[k + ".write"] = (
                F.normalize(truth.T @ (h - h.mean(0))) * h.norm(dim=1).median()
            )
    meta["mode"] = "centroids"
    save_file(w, file, metadata=meta)
    return w


def shortlist(r, y, programs, limit=10):
    t = tick()
    discrepancy = r.calibrate(DEEP)
    c = tick()
    z, risk = r.predict(programs)
    approx = score(z, y).cpu().numpy()
    d = tick()
    need(np.isfinite(approx).all(), "bad scores")
    order = np.argsort(-approx[:, 0], kind="stable")
    # Include the first route into every block and strong routes with different sources.
    pick = []
    seen = set()
    for i in order:
        target = programs[i][-1].target
        if target not in seen and risk[i] <= 0.78:
            pick.append(i)
            seen.add(target)
    for i in order:
        if i not in pick and risk[i] <= 0.78:
            pick.append(i)
        if len(pick) >= limit:
            break
    good = r.z.argmax(-1) == y
    trials = []
    for i in pick:
        edges = programs[i]
        a, b, n = r.replay(edges)
        trials.append(
            record(
                r,
                edges,
                b,
                y,
                None,
                good,
                forecast=view(z[i], y),
                risk=risk[i],
                executed=n,
                cascade=r.cascade(a),
            )
        )
    winner = max(trials, key=lambda item: item["utility"] - 0.002 * len(item["losses"]))
    log(
        "round",
        len(programs),
        winner["program"],
        winner["correct"],
        len(winner["losses"]),
        round(winner["utility"], 4),
    )
    return dict(
        parent=name(r.parent),
        baseline=view(r.z, y),
        predictions=[
            dict(program=name(p), risk=risk[i], utility=float(approx[i, 0]))
            for i, p in enumerate(programs)
        ],
        trials=trials,
        winner=winner["program"],
        calibration_s=c - t,
        forecast_s=d - c,
        replay_s=tick() - d,
        discrepancy=discrepancy,
    )


def search(m, w, f, data, out):
    sel = np.random.default_rng(173).permutation(np.flatnonzero(data["split"] == 1))[
        :64
    ]
    batch = {k: v[sel] for k, v in f.items()}
    y = torch.tensor(data["label"][sel], device="cuda")
    sources = [
        "eye",
        "p17",
        "p21",
        "p23",
        "v23",
        "v21",
        "h03",
        "h07",
        "h13",
        "h19",
        "h27",
        "h33",
        "h39",
    ]
    atoms = [
        Edge(a, b, g)
        for a in sources
        for b in DEEP
        if index(a) < index(b)
        for g in [-0.1, 0.05, 0.14, 0.27, 0.48, 0.72]
    ]
    r = Replay(m, w, batch)
    first = shortlist(r, y, [[e] for e in atoms])
    del r
    parent = parse(first["winner"])
    r = Replay(m, w, batch, parent)
    second = shortlist(
        r, y, [parent + [e] for e in atoms if e.target != parent[0].target]
    )
    del r
    # Compare to same original baseline for both parents.
    r = Replay(m, w, batch)
    contenders = [parse(a["winner"]) for a in [first, second]]
    records = []
    for p in contenders:
        a, b, n = r.replay(p)
        records.append(
            record(
                r, p, b, y, None, r.z.argmax(-1) == y, executed=n, cascade=r.cascade(a)
            )
        )
    final = max(records, key=lambda item: item["utility"] - 0.002 * len(item["losses"]))
    need("answer" not in final["program"], "terminal skip")
    write(
        out / "freeze.json",
        dict(
            host=m.digest,
            hash=sha(out / "native.safetensors"),
            indices=sel.tolist(),
            first=first,
            second=second,
            final=final,
        ),
    )
    log("frozen", final["program"])
    return parse(final["program"])


@torch.no_grad()
def replicate(m, w, plan, out):
    fpath = ROOT / "replica/vision.safetensors"
    panel = ROOT / "replica/replica.npz"
    with safe_open(fpath, framework="pt") as f:
        need(f.metadata()["panel"] == sha(panel), "changed photos")
        with safe_open(ROOT / "features.safetensors", framework="pt") as base:
            need(f.metadata()["donor"] == base.metadata()["donor"], "changed vision")
    d = np.load(panel)
    f = load_file(fpath, device="cuda")
    y = torch.tensor(d["label"], device="cuda")
    ps = {
        "parent": [],
        "late": parse(read(ROOT / "study/sealed.json")["program"]),
        "deep": plan,
    }
    if len(plan) > 1:
        ps.update({f"edge{i + 1}": [e] for i, e in enumerate(plan)})
    cats = {k: [] for k in ps}
    all_ids = []
    proofs = []
    for ix in np.array_split(np.arange(len(y)), 6):
        r = Replay(m, w, {k: v[ix] for k, v in f.items()})
        for key, p in ps.items():
            if key == "parent":
                a, b = r.base, r.z
            else:
                a, b = r.full(p)
            if key == "deep":
                s, z, n = r.replay(p)
                proofs.append(parity(s, z, a, b))
                all_ids.append(tokens_all(m, w, a))
            cats[key].append(b)
    ok = torch.cat(cats["parent"]).argmax(1) == y
    results = {
        k: record(None, ps[k], torch.cat(v), y, None, ok) for k, v in cats.items()
    }
    for p in ["eye", "p21"]:
        scores = F.normalize(f[p] - w[p + ".center"]) @ w[p + ".A"]
        results[p] = dict(
            correct=int((scores.argmax(-1) == y).sum()), pred=scores.argmax(-1).tolist()
        )
    write(
        out / "replication.json",
        dict(
            frozen=sha(out / "freeze.json"),
            panel=sha(panel),
            results=results,
            truth=y.tolist(),
            parity=proofs,
            all_vocab=int((torch.cat(all_ids) == w["ids"][y]).sum()),
            promoted=False,
        ),
    )
    log("replication", [(k, row["correct"]) for k, row in results.items()])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    d = np.load(ROOT / "photos.npz")
    w = native_weights(d, out / "native.safetensors")
    m = load_joint(VOICE)
    f = load_file(ROOT / "features.safetensors", device="cuda")
    plan = search(m, w, f, d, out)
    replicate(m, w, plan, out)
