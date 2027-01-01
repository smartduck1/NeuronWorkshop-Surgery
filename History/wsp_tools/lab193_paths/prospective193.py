"""Check a saved child against two earlier stages and the vision control on a prospectively reserved third panel."""

from model193 import *
from experiment193 import parse, name


def verify(folder, receipt):
    proof = read(receipt)
    deep = proof["parent"]
    next_step = proof["trials"][0]["program"]
    panel = folder / "replica.npz"
    need(sha(panel) == read(folder / "replica.json")["file"], "panel mismatch")
    write(
        folder / "locked.json",
        dict(
            parent=deep,
            plan=next_step,
            hash=sha(receipt),
            model=proof["model"],
            input_hash=sha(panel),
        ),
    )
    m = load_sight(ROOT / "DorySight")
    need(m.digest == proof["model"] and deep == m.program, "different parent")
    w = m.branch("route")
    d = np.load(panel)
    photos = torch.from_numpy(d["image"]).cuda()
    rows = {k: [] for k in ["original", "two", "three", "p21"]}
    checks = []
    pred = []
    replay = 0
    full = 0
    setup = 0
    for i, part in enumerate(photos.split(80)):
        x = [tower(a, m.branch("vision")) for a in part.split(20)]
        f = {k: torch.cat([v[k] for v in x]) for k in x[0]}
        t = tick()
        r = Replay(m, w, f, parse(deep))
        setup += tick() - t
        a, b = r.full([])
        t = tick()
        s, z, n = r.replay(parse(next_step))
        mid = tick()
        u, v = r.full(parse(next_step))
        end = tick()
        replay += mid - t
        full += end - mid
        checks.append(parity(s, z, u, v))
        pred.extend(tokens_all(m, w, s).tolist())
        raw = F.normalize(f["p21"] - w["p21.center"]) @ w["p21.A"]
        for key, val in [("original", b), ("two", r.z), ("three", z), ("p21", raw)]:
            rows[key].extend(val.argmax(1).tolist())
        if i % 8 == 0:
            log("verified groups", i + 1)
    y = d["label"]
    good = {k: np.array(v) == y for k, v in rows.items()}
    report = dict(
        correct={k: int(v.sum()) for k, v in good.items()},
        n=len(y),
        measured=rows,
        truth=y.tolist(),
        first_impact=n,
        proofs=checks,
        token_correct=int((np.array(pred) == w["ids"].cpu().numpy()[y]).sum()),
        wins=np.where(good["three"] & ~good["two"])[0].tolist(),
        losses=np.where(good["two"] & ~good["three"])[0].tolist(),
        tape_seconds=setup,
        replay_seconds=replay,
        full_seconds=full,
        lock=sha(folder / "locked.json"),
        promoted=False,
    )
    write(folder / "result.json", report)
    log(
        report["correct"],
        "wins",
        len(report["wins"]),
        "losses",
        len(report["losses"]),
        setup,
        replay,
        full,
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
