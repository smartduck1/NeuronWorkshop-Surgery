"""Try paths on a photo or labeled validation panel. A forecast never authorizes a saved model change."""

from model193 import *
from experiment193 import name, parse, view
from paint193 import save_image
from joint192 import save_audio
from PIL import Image, ImageOps
import argparse
from dataclasses import asdict

sys.path.append(str(TOOLS))
from wsp_live_surgery import immutable


def unpack(code, m):
    return parse(m.program if code == "deep" else code)


def photo(file):
    with Image.open(file) as im:
        need(im.width * im.height <= 35_000_000, "image too large")
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def examine(m, a):
    lineage = None
    if a.resume:
        raw = a.resume.read_bytes()
        info = json.loads(raw)
        need(
            info.get("version") == 193 and info.get("model") == m.digest,
            "different checkpoint",
        )
        need(
            a.parent == "parent" and 0 <= a.branch < len(info.get("trials", [])),
            "invalid saved branch",
        )
        selected = info["trials"][a.branch]
        need(
            selected["weight"] is None,
            "a physical edit is temporary. Reapply explicitly with --weight",
        )
        a.parent = selected["program"]
        lineage = dict(hash=hashlib.sha256(raw).hexdigest(), index=a.branch)
    parent = unpack(a.parent, m)
    plans = [
        unpack(code, m)
        for code in (a.program or ([a.parent] if a.weight or a.resume else ["deep"]))
    ]
    if a.add:
        need(not a.program, "choose complete programs or additions")
        plans = [parent + parse(s) for s in a.add]
    edit = WeightEdit.parse(a.weight) if a.weight else None
    need(
        1 <= len(plans) <= 512 and (edit is None or len(plans) == 1),
        "use one path with a matrix edit",
    )
    validate(parent, m.branch("route"))
    for plan in plans:
        validate(plan, m.branch("route"))
    labels = None
    if a.image:
        data = photo(a.image)[None]
        source = dict(image=sha(a.image), width=data.shape[2], height=data.shape[1])
    elif a.panel:
        need(
            10 <= a.panel <= 60 and a.panel % 10 == 0,
            "panel needs a multiple of ten from 10 through 60",
        )
        d = np.load(ROOT / "photos.npz")
        ids = np.stack(
            [
                np.flatnonzero((d["split"] == 1) & (d["label"] == k))[: a.panel // 10]
                for k in range(10)
            ]
        ).T.flatten()
        data = d["image"][ids]
        labels = torch.tensor(d["label"][ids], device="cuda")
        source = dict(validation_rows=ids.tolist(), hash=sha(ROOT / "photos.npz"))
    else:
        need(0 <= a.sample < 600, "sample number must be 0 to 599")
        p = ROOT / "replica/replica.npz"
        data = np.load(p)["image"][[a.sample]]
        source = dict(sample=a.sample, hash=sha(p))
    t = tick()
    r = m.photos(torch.from_numpy(data).cuda(), parent)
    start = tick()
    forecast = []
    targets = {e.target for plan in plans for e in set(parent) ^ set(plan)}
    if edit is None and targets - {"answer"}:
        r.calibrate(targets)
        mid = tick()
        guess, risk = r.predict(plans)
        for p, b, q in zip(plans, guess, risk):
            forecast.append(
                dict(
                    program=name(p),
                    prediction=b.argmax(1).tolist(),
                    ratio=q,
                    review=q > 0.65 or len(p) > 1,
                    metrics=view(b, labels) if labels is not None else None,
                )
            )
        duration = tick() - mid
    else:
        mid = start
        duration = 0.0
    order = list(range(len(plans)))
    if labels is not None and forecast:
        order.sort(key=lambda i: -forecast[i]["metrics"]["utility"])
    if a.top:
        need(
            labels is not None and forecast and a.top >= 1,
            "shortlisting requires labeled cases and a hidden edit",
        )
        order = order[: a.top]
    rows = []
    for i in order:
        p = plans[i]
        t0 = tick()
        if edit:
            s, z, n, proof = r.surgery(edit, p, True)
        else:
            s, z, n = r.replay(p)
            proof = parity(s, z, *r.full(p)) if a.full else None
        elapsed = tick() - t0
        b = z.argmax(1)
        winner = tokens_all(m, r.w, s)
        trace = r.cascade(s)
        row = dict(
            program=name(p),
            weight=asdict(edit) if edit else None,
            prediction=b.tolist(),
            logit_change=(z - r.z).tolist(),
            words=[LABELS[k] for k in b.tolist()],
            vocabulary_ids=winner.tolist(),
            vocabulary_text=[m.tokenizer.decode([k]) for k in winner.tolist()],
            executed=n,
            skipped=56 - n,
            seconds=elapsed,
            full_check=proof,
            first_change=next((u["port"] for u in trace if u["changed"]), None),
            cascade=trace,
        )
        if labels is not None:
            prev = r.z.argmax(1) == labels
            now = b == labels
            row.update(
                metrics=view(z, labels),
                wins=torch.where(now & ~prev)[0].tolist(),
                losses=torch.where(prev & ~now)[0].tolist(),
            )
        rows.append(row)
        log(
            row["program"],
            "first change",
            row["first_change"],
            "replayed",
            n,
            "of 56",
            row.get("metrics") or row["words"],
        )
    if a.say:
        need(
            len(rows) == 1 and len(data) == 1,
            "speaking requires a single picture and path",
        )
        wave, info = m.speak("My best guess is a " + rows[0]["words"][0] + ".")
        save_audio(a.out / "guess.wav", wave)
        rows[0].update(speech=info)
    return dict(
        source=source,
        classes=LABELS,
        lineage=lineage,
        parent=name(parent),
        parent_logits=r.z.tolist(),
        parent_prediction=r.z.argmax(1).tolist(),
        parent_metrics=view(r.z, labels) if labels is not None else None,
        prefix_s=start - t,
        setup_s=mid - start,
        forecast_s=duration,
        forecasts=forecast,
        trials=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "DorySight")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--image", type=Path)
    mode.add_argument("--sample", type=int, default=0)
    mode.add_argument("--panel", type=int)
    mode.add_argument("--draw", nargs=2, metavar=("COLOR", "SHAPE"))
    parser.add_argument("--parent", default="parent")
    parser.add_argument(
        "--resume", type=Path, help="read a previous receipt as the parent"
    )
    parser.add_argument(
        "--branch",
        type=int,
        default=0,
        help="zero-based index in the previous trials list",
    )
    parser.add_argument(
        "--add", action="append", help="append to the parent. Repeat for alternatives"
    )
    parser.add_argument(
        "--program",
        action="append",
        help="parent, deep, or comma-separated edges. Repeat for several alternatives.",
    )
    parser.add_argument(
        "--weight", help="physical MLP down projection, layer,row,column,delta"
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--say", action="store_true")
    parser.add_argument("--top", type=int)
    a = parser.parse_args()
    need(not a.out.exists(), "supply a fresh destination")
    if a.draw:
        need(
            a.draw[0] in COLORS
            and a.draw[1] in SHAPES
            and not any([a.weight, a.program, a.say, a.top, a.resume, a.add]),
            str((COLORS, SHAPES)),
        )
    need(a.branch == 0 or a.resume, "--branch needs --resume")
    m = load_sight(a.model)
    a.out.mkdir(parents=True)
    if a.draw:
        color, shape = a.draw
        save_image(m.draw(shape, color), a.out / "image.png")
        result = dict(color=color, shape=shape, image=sha(a.out / "image.png"))
    else:
        result = examine(m, a)
    result.update(
        version=193,
        model=m.digest,
        code={
            k: sha(Path(__file__).with_name(k + ".py"))
            for k in ["paths193", "explore193", "model193", "paint193", "vision193"]
        },
        promoted=False,
    )
    log("receipt", immutable(a.out / "receipt.json", result))


if __name__ == "__main__":
    main()
