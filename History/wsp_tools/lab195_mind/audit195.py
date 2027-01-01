"""Raw-photo replay. Changing only the last map permits exact sharing of the earlier blocks."""

from base195 import *
from studio194 import *
from repair194 import summary


def token_metrics(m, w, t, y):
    decoded = [m.tokenizer.decode([k]) for k in t]
    accept = [s.strip().casefold() == LABELS[int(k)] for s, k in zip(decoded, y)]
    return dict(
        strict=int((torch.tensor(t) == w["ids"].cpu()[y]).sum()),
        normalized=sum(accept),
        normalized_mask=accept,
        ids=t,
        decoded=decoded,
    )


@torch.no_grad()
def run(m, out):
    out.mkdir()
    lock = read(WORK / "retain/lock.json")
    w = m.branch("route")
    old = dict(w)
    with safe_open(PARENT / "model.safetensors", framework="pt") as f:
        old["h55.A"] = f.get_tensor("route.h55.A").cuda()
    edit = load_file(WORK / "retain/deltas.safetensors", device="cuda")[
        "change" + str(lock["selected"])
    ]
    need(
        torch.equal(w["h55.A"], old["h55.A"] + edit) and m.program == lock["program"],
        "wrong weights",
    )
    need(lock["panel"] == sha(WORK / "unseen.npz"), "panel drift")
    results = {}
    ids59 = read(LAB / "approved/heldout.json")["results"]["repaired"]
    ids51 = read(PRE / "prospect/result.json")
    for key, file in [
        ("known", PRE / "prospect/replica.npz"),
        ("recent", LAB / "reserved.npz"),
        ("fresh", WORK / "unseen.npz"),
    ]:
        d = np.load(file)
        y = torch.tensor(d["label"], dtype=torch.long)
        p = []
        q = []
        a = []
        b = []
        raw = []
        plan = parse(m.program)
        for i, x in enumerate(torch.from_numpy(d["image"]).cuda().split(80)):
            f = [tower(t, m.branch("vision")) for t in x.split(20)]
            r = Replay(m, w, {k: torch.cat([v[k] for v in f]) for k in f[0]}, plan)
            states = dict(r.base)
            p.extend(logits(m, old, states, plan).argmax(-1).tolist())
            q.extend(r.z.argmax(-1).tolist())
            a.extend(tokens_all(m, old, states).tolist())
            b.extend(tokens_all(m, w, r.base).tolist())
            raw.extend(
                (F.normalize(r.base["eye"].float() - w["eye.center"]) @ w["eye.A"])
                .argmax(-1)
                .tolist()
            )
            if i % 10 == 0:
                log(key, i)
        u, v = torch.tensor(p), torch.tensor(q)
        res = summary(v, y, u)
        res.update(
            n=len(y),
            was=int((u == y).sum()),
            prior=p,
            truth=y.tolist(),
            source=sha(file),
            indices=d["index"].tolist(),
            eye=int((torch.tensor(raw) == y).sum()),
            tokens=token_metrics(m, w, b, y),
            old_tokens=token_metrics(m, w, a, y),
        )
        if key != "fresh":
            previous = read(LAB / "approved/live.json")["results"][
                "known" if key == "known" else "blind"
            ]["pred"]
            expected = lock["trials"][lock["selected"]][key]["pred"]
            need(p == previous and q == expected, "raw replay differs from capture")
            track = ids51 if key == "known" else ids59
            res.update(
                preserved=int((v == y)[track["wins"]].sum()),
                restored=int((v == y)[track["losses"]].sum()),
            )
        log(
            key,
            res["was"],
            res["correct"],
            res["eye"],
            len(res["wins"]),
            len(res["losses"]),
            res["tokens"]["strict"],
            res["tokens"]["normalized"],
        )
        results[key] = res
        write(out / (key + ".json"), res)
    write(
        out / "report.json",
        dict(
            model=m.digest,
            parent=lock["host"],
            code=sha(__file__),
            hashes={k: sha(out / (k + ".json")) for k in results},
        ),
    )


if __name__ == "__main__":
    from mind195 import load_mind

    run(load_mind(WORK / "DoryMind"), Path(sys.argv[1]))
