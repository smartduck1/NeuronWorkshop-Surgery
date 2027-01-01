"""Evaluate and retain the complete test distribution. Predictions have no access to future frames or audio."""

from fit_fall197 import *
from scipy.io import wavfile
from PIL import Image, ImageDraw, ImageFont


def stats(pred, truth):
    s, m, e = pred
    a, b, c = truth
    predprob = m.softmax(-1)
    return dict(
        spectrum_mae=(s - a).abs().mean((1, 2)),
        envelope_db=(e - c).abs().mean(1) * 8.6858896,
        peak_ms=(e.argmax(-1) - c.argmax(-1)).abs().float() * 20,
        movement_kl=F.kl_div(m.log_softmax(-1), b, reduction="none").sum(-1).mean(-1),
        motion_match=(predprob.argmax(-1) == b.argmax(-1)).float().mean(1),
    )


def summarize(items, sel):
    return dict(n=int(sel.sum()), **{k: float(v[sel].mean()) for k, v in items.items()})


def overlay(image, field):
    # Forecast probability only. The pixels underneath are the final available observation.
    pic = Image.fromarray(image).resize((512, 288), Image.Resampling.BILINEAR)
    shade = (field / field.max().clip(min=1e-6)) ** 0.8
    mask = Image.fromarray((shade * 202).astype(np.uint8)).resize(
        pic.size, Image.Resampling.BILINEAR
    )
    return Image.composite(Image.new("RGB", pic.size, (14, 206, 255)), pic, mask)


def dump(dest, name, w):
    x = w.detach().cpu().numpy()
    peak = np.abs(x).max()
    need(np.isfinite(x).all() and peak > 1e-8, "invalid audio")
    with (dest / name).open("xb") as f:
        wavfile.write(f, 16000, (x * 0.82 / peak * 32767).astype("<i2"))


@torch.no_grad()
def test(block, model, dest):
    dest.mkdir()
    v, a, z, keys = dataset()
    train = targets(v[z == 0], a[z == 0])
    idx = torch.where(z == 2)[0].tolist()
    keys = [keys[i] for i in idx]
    v = v[z == 2]
    a = a[z == 2]
    n = len(a)
    need(n > 0 and not set(group(k) for k in keys) - set(HOLD), "test mismatch")
    write(
        dest / "sealed.json",
        dict(
            held=HOLD,
            n=n,
            ids=keys,
            weights=sha(WORLD / "soundfall/weights.safetensors"),
            code=sha(__file__),
            seed=271812,
        ),
    )

    def forward(x):
        return tuple(
            torch.cat(parts) for parts in zip(*(model(block, y) for y in x.split(24)))
        )

    preds = {}
    for t in [6, 9, 11]:
        preds["frame" + str(t)] = forward(v[:, :t])
    preds["still"] = forward(v[:, :1].expand(-1, 11, -1, -1, -1))
    order = np.random.default_rng(271812).permutation(n)
    shifted = torch.tensor(np.roll(order, 1)[order.argsort()], device=v.device)
    preds["wrong_clip"] = tuple(x[shifted] for x in preds["frame11"])
    # Compare with fixed average statistics and a robust median baseline.
    avg, act, loud = train
    for mode in ["average", "median"]:

        def reduce(t):
            return t.mean(0) if mode == "average" else t.median(0).values

        preds[mode] = (
            reduce(avg).expand(n, -1, -1),
            act.mean(0).log().expand(n, -1, -1),
            reduce(loud).expand(n, -1),
        )
    forecast = preds["frame11"]
    estimate = to_wave(forecast[0])
    save_file(
        {
            k + "." + str(i): x.cpu().contiguous().clone()
            for k, parts in preds.items()
            for i, x in enumerate(parts)
        },
        dest / "outputs.safetensors",
    )
    # Only the evaluator accesses future targets from here.
    truth = targets(v, a)
    peak = a.abs().argmax(1) / 16000
    masks = {
        "all": torch.ones(n, dtype=torch.bool, device=v.device),
        "later_peak": peak >= 0.40,
    }
    masks.update(
        {
            k: torch.tensor([group(name) == k for name in keys], device=v.device)
            for k in HOLD
        }
    )
    chart = {}
    metrics = {}
    for mode, pred in preds.items():
        record = stats(pred, truth)
        metrics[mode] = {k: x.tolist() for k, x in record.items()}
        chart[mode] = {label: summarize(record, mask) for label, mask in masks.items()}
        log(mode, chart[mode]["all"])
    write(
        dest / "summary.json",
        dict(
            results=chart,
            metrics=metrics,
            peak=peak.tolist(),
            source=sha(dest / "outputs.safetensors"),
        ),
    )
    examples = []
    for cat in HOLD:
        # The first eligible example in archive name order per family, never selected by model score.
        i = int(torch.where(masks[cat] & masks["later_peak"])[0][0])
        sub = dest / cat
        sub.mkdir()
        dump(sub, "anticipated.wav", estimate[i])
        dump(sub, "observed.wav", a[i, 6400:12800])
        for t in [6, 9, 11]:
            field = preds["frame" + str(t)][1][i].softmax(-1).reshape(6, 18, 32)
            intensity = field[:3].mean(0).cpu().numpy()
            overlay(v[i, t - 1].cpu().numpy(), intensity).save(
                sub / f"prediction{t}.png"
            )
        for f in [10, 12, 15, 18, 21, 23]:
            Image.fromarray(v[i, f].cpu().numpy()).resize(
                (512, 288), Image.Resampling.BILINEAR
            ).save(sub / f"frame{f}.png")
        examples.append(
            dict(
                group=cat,
                index=i,
                source=keys[i],
                predicted_bin=int(forecast[2][i].argmax()),
                actual_bin=int(truth[2][i].argmax()),
            )
        )
    write(dest / "examples.json", examples)


if __name__ == "__main__":
    model = Fall()
    model.load_state_dict(load_file(WORLD / "soundfall/weights.safetensors"))
    test(layer196(), model.cuda().eval(), Path(sys.argv[1]))
