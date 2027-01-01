"""Reopen one physical file and recompute the second panel from pixels, reserve grid from text, and a spoken label."""

from model193 import *
from experiment193 import parse
from paint193 import save_image
from joint192 import save_audio


def confirm(path, out):
    out.mkdir()
    m = load_sight(path)
    log("opened", m.digest)
    x = np.load(ROOT / "replica/replica.npz")
    ref = read(ROOT / "deep/replication.json")
    xs = torch.from_numpy(x["image"]).cuda()
    features = [tower(a, m.branch("vision")) for a in xs.split(24)]
    f = {k: torch.cat([v[k] for v in features]) for k in features[0]}
    w = m.branch("route")
    p = parse(m.program)
    ids = []
    chosen = []
    confidence = []
    for ix in np.array_split(np.arange(len(xs)), 6):
        r = Replay(m, w, {k: v[ix] for k, v in f.items()})
        a, b = r.full(p)
        chosen.extend(b.argmax(-1).tolist())
        ids.extend(tokens_all(m, w, a).tolist())
        confidence.extend((b / 6).softmax(-1).max(-1).values.tolist())
    correct = sum(a == b for a, b in zip(chosen, ref["truth"]))
    match = sum(a == b for a, b in zip(chosen, ref["results"]["deep"]["pred"]))
    log("photos", correct, "agreement", match)
    need(chosen == ref["results"]["deep"]["pred"], "checkpoint labels differ")
    need(ids == w["ids"][chosen].tolist(), "vocabulary changed")
    t, u = torch.tensor(read(ROOT / "paint/evidence.json")["reserved"]).T
    y = render(m.branch("paint"), language(m, SHAPES)[t], language(m, COLORS)[u])
    grid = y.reshape(4, 6, 3, 128, 128).permute(2, 0, 3, 1, 4).reshape(3, 512, 768)
    save_image(grid, out / "live.png")
    need(sha(out / "live.png") == sha(ROOT / "paint/product.png"), "different pixels")
    log("identical grid")
    label = LABELS[chosen[0]]
    wave, row = m.speak("My best guess is a " + label + ".")
    save_audio(out / "label.wav", wave)
    log("voice", row["text"], row["duration"])
    write(
        out / "verified.json",
        dict(
            checkpoint=m.digest,
            program=m.program,
            labels=chosen,
            correct=int(correct),
            matches=int(match),
            tokens=ids,
            confidence=confidence,
            grid=sha(out / "live.png"),
            voice=row,
            first_photo=0,
        ),
    )
    # Exercise public API on a single input, with a changed edge in an already edited branch.
    session = m.photos(xs[:1], p[:1])
    session.calibrate(["h39"])
    pred, risk = session.predict([p])
    s, z, n = session.replay(p)
    a, b = session.full(p)
    save_image(m.draw("star", "orange"), out / "star.png")
    write(
        out / "interactive.json",
        dict(
            **parity(s, z, a, b),
            risk=risk,
            estimate=pred[0].argmax(1).tolist(),
            label=z.argmax(1).tolist(),
            executed=n,
            cascade=session.cascade(s),
        ),
    )
    log("interactive OK")


if __name__ == "__main__":
    confirm(Path(sys.argv[1]), Path(sys.argv[2]))
