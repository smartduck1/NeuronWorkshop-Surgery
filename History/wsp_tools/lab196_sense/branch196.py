"""Compare an isolated language-weight change with the untouched model. Record speech on new, real audio."""

from load196 import *
from prompts196 import curriculum, tests
from intervene196 import protected_edit, temporary
from fit_ears196 import inputs
from bench196 import colors
from fit_turn196 import teacher
from fit_ears196 import target

PARAM = "model.layers.34.exchange.question.0.weight"


@torch.no_grad()
def train(m, out):
    out.mkdir()
    trusted = read(SITE / "exchange/protocol.json")["questions"]
    known = "After rotating, which color will be nearest the viewer?"
    extra = curriculum()
    exam = tests()
    seen = [q.casefold() for arr in trusted + extra + exam + [[known]] for q in arr]
    need(len(seen) == len(set(seen)), "duplicate questions")
    w = m.get_parameter(PARAM)

    def capture(group):
        return torch.cat(
            [F.normalize(question(m, s)[0][:, -1].float()) * 32 for s in group]
        )

    a = [capture(group) for group in trusted]
    b = [capture(group) for group in extra]
    anchors = torch.cat(a)
    output = torch.cat(
        [(u @ w.T).mean(0, keepdim=True).expand(len(x), -1) for u, x in zip(a, b)]
    )
    update, info = protected_edit(
        w, torch.cat(b), output, anchors, ridge=1.5, limit=0.45
    )
    save_file({"delta": update.cpu().contiguous()}, out / "edit.safetensors")
    write(
        out / "lock.json",
        dict(
            parent=m.digest,
            parameter=PARAM,
            measure=info,
            anchors=trusted,
            training=extra,
            exams=exam,
            prior_probe=known,
            sha=sha(out / "edit.safetensors"),
            source=sha(__file__),
        ),
    )
    log("protected", info)
    return update


@torch.no_grad()
def compare(m, delta, out):
    lock = read(out / "lock.json")
    data = read(SITE / "checks/paired.json")
    feat, y, fold, *_ = inputs()
    ids = data["which"]
    feat = feat[fold == 2][ids]
    y = y[fold == 2][ids]
    p = torch.tensor(data["poses"], device="cuda")
    q = teacher(target(y)) @ p
    kinds = torch.arange(80, device="cuda").repeat(4) % 3
    rgb = paint(p, m.visual_atlas(), kinds)
    signals = torch.cat(
        [
            m.predict(rgb[k : k + 20], feat[k : k + 20])[-1]
            for k in range(0, len(feat), 20)
        ]
    )
    gold = [colors(p), colors(q), ["speech"] * len(y), [WORDS[i] for i in y.tolist()]]
    prompts = (
        [(i, "anchor", s) for i, s in enumerate(ASK)]
        + [(1, "seen-error", lock["prior_probe"])]
        + [(i, "new", s) for i, group in enumerate(lock["exams"]) for s in group]
    )
    values = []
    for i, group, s in prompts:
        h = question(m, s)

        def readout():
            ids = torch.cat(
                [
                    reply(m, m.model.layers[34].exchange, h, x).argmax(-1)
                    for x in signals.split(16)
                ]
            )
            return [m.tokenizer.decode([j]).strip() for j in ids.tolist()]

        old = readout()
        with temporary(m, PARAM, delta):
            new = readout()
        b = [s == t for s, t in zip(old, gold[i])]
        a = [s == t for s, t in zip(new, gold[i])]
        rec = dict(
            task=i,
            group=group,
            question=s,
            before=sum(b),
            after=sum(a),
            n=len(a),
            wins=[j for j in range(len(a)) if a[j] and not b[j]],
            losses=[j for j in range(len(a)) if b[j] and not a[j]],
            old=old,
            new=new,
        )
        log(group, i, sum(b), sum(a), len(rec["losses"]))
        values.append(rec)
    write(out / "paired.json", dict(results=values, lock=sha(out / "lock.json")))


def readback(m, out):
    d = read(SITE / "reading.json")
    need(sha(SITE / "reading.npz") == d["waves"], "changed recordings")
    waves = np.load(SITE / "reading.npz")
    answers = []
    for i, row in enumerate(d["records"]):
        text = m.transcribe(torch.tensor(waves["a" + str(i)], device="cuda"))
        answers.append(dict(id=row["id"], heard=text))
        if not i % 15:
            log("human speech", i)
    write(out / "asr.json", answers)


def main(out):
    m = load_sense()
    delta = train(m, out)
    compare(m, delta, out)
    readback(m, out)
    from use196 import examples

    examples(m, out / "live")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
