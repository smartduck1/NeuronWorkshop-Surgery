"""Render or read single digits using one checkpoint. Optional short gradient loop on the media input only."""

from melded import load, require, signal, wiring, torch, np, Path, json
from teacher import features
from surgery import cycle
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly
import argparse
import torch.nn.functional as F


def generate(model, tok, digits, angle):
    ids = [int(i) for i in digits]
    spec = [[2, 0, i, angle] for i in ids] + [
        [3, 0, i, k] for i in ids for k in range(6)
    ]
    y = signal(model, tok, spec, np.zeros((len(spec), 2254), np.float32))
    return (y[: len(ids), 10:266] / 0.28).clone(), (
        y[len(ids) :, 10:1034].reshape(-1, 6144) / 0.28
    ).clone()


def spectrogram(x):
    # Exact periodic Hann, zero-padding, active-region bins as in the teacher.
    w = torch.hann_window(320, device=x.device)
    a = torch.stft(
        F.pad(x, (0, (-x.shape[1]) % 80)),
        320,
        80,
        320,
        w,
        center=True,
        pad_mode="constant",
        return_complex=True,
    ).transpose(1, 2)
    a = torch.log1p(a.abs() * (300 / 160))
    rows = []
    for row, t in zip(x, a):
        ix = torch.where(row.abs() > 0.012)[0]
        require(len(ix) >= 12, "inaudible audio")
        edges = np.linspace(
            max(0, int(ix[0]) // 80 - 1), min(len(t), int(ix[-1]) // 80 + 2), 15
        )
        rows.append(
            torch.stack(
                [
                    t[int(i) : max(int(i) + 1, int(j))].mean(0)
                    for i, j in zip(edges, edges[1:])
                ]
            )
        )
    return torch.stack(rows).flatten(1)


def panel(tag, x):
    if tag == 1:
        return spectrogram(x)
    return F.pad(x, (0, 2254 - 256))


def recognize(model, tok, tag, x):
    return signal(model, tok, [[tag, 0, 0, 0]] * len(x), panel(tag, x))[:, :10]


def refine(model, tok, tag, x, targets, steps):
    # This scores the actual internal channel. Stop the backward graph after its last ancestor.
    class Done(Exception):
        pass

    y0 = x.detach().clone()
    budget = 0.04 if tag == 0 else 0.001

    def one(y):
        y = y.detach().requires_grad_(True)
        emb = wiring(model, tok, [[tag, 0, 0, 0]] * len(y), panel(tag, y))
        buf = []

        def hook(m, args, out):
            buf.append(out[:, 1, :10].float())
            raise Done

        h = model.model.layers[0].mlp.register_forward_hook(hook)
        try:
            model.model(inputs_embeds=emb, use_cache=False)
        except Done:
            pass
        finally:
            h.remove()
        loss = F.cross_entropy(buf[0] * 6, targets, reduction="sum")
        grad = torch.autograd.grad(loss, y)[0]
        require(torch.isfinite(grad).all(), "non-finite gradient")
        new = y.detach() - grad / (
            grad.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
        ) * (budget * 0.4)
        return (y0 + (new - y0).clamp(-budget, budget)).clamp(-1.05, 1.05)

    points, stop = cycle(one, y0, limit=steps)
    score = []
    for pt in points:
        logits = recognize(model, tok, tag, pt)
        score.append(
            dict(
                loss=float(F.cross_entropy(logits * 6, targets)),
                correct=int((logits.argmax(1) == targets).sum()),
                max_change=float((pt - y0).abs().max()),
            )
        )
    return dict(steps=score, stop=stop)


def draw(out, pics, voices):
    images = (np.clip(pics.detach().cpu().numpy(), 0, 1) * 255).round().astype("uint8")
    w = 16 * len(images)
    pixels = np.concatenate(images.reshape(-1, 16, 16), axis=1)
    img = Image.fromarray(pixels)
    img.save(out / "digits.png")
    img.resize((w * 7, 112), Image.Resampling.NEAREST).save(out / "magnified.png")
    wave = voices.detach().cpu().numpy()
    wavfile.write(
        str(out / "voice.wav"),
        8000,
        (np.clip(wave.flatten(), -1, 1) * 32767).round().astype("<i2"),
    )
    np.savez(out / "raw.npz", pixels=pics.detach().cpu().numpy(), samples=wave)


def demo(model, tok, digits, angle, out, steps):
    require(
        1 <= len(digits) <= 32 and all(s in "0123456789" for s in digits),
        "one to 32 digits",
    )
    require(0 <= steps <= 16, "feedback limit")
    require(not out.exists(), "choose a new output directory")
    pics, voices = generate(model, tok, digits, angle)
    result = dict(request=digits, angle=angle)
    targets = torch.tensor(list(map(int, digits)), device=pics.device)
    for tag, x in enumerate((pics, voices)):
        name = ["sight", "hearing"][tag]
        result[name] = dict(
            read="".join(
                str(i) for i in recognize(model, tok, tag, x).argmax(1).tolist()
            )
        )
        if steps:
            result[name]["gradient"] = refine(model, tok, tag, x, targets, steps)
    out.mkdir(exist_ok=False, parents=True)
    draw(out, pics, voices)
    (out / "report.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--image", type=Path)
    g.add_argument("--wav", type=Path)
    g.add_argument("--digits", default="0123456789")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--angle", type=int, default=3)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    require(a.image or a.wav or a.out, "provide --out for generation")
    m, t = load(a.model)
    if not (a.image or a.wav):
        print(demo(m, t, a.digits, a.angle, a.out, a.steps))
        return
    if a.image:
        x = (
            np.asarray(
                Image.open(a.image)
                .convert("L")
                .resize((16, 16), Image.Resampling.LANCZOS),
                np.float32,
            )
            / 255.0
        )
        if np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]]).mean() > 0.5:
            x = 1 - x
    else:
        sr, w = wavfile.read(str(a.wav))
        require(
            0 < sr <= 192000 and 0 < len(w) <= sr * 5, "single short utterance required"
        )
        x = w.astype("float32")
        if w.dtype == np.uint8:
            x -= 128
        if x.ndim == 2:
            x = x.mean(1)
        x = resample_poly(x, 8000, sr)
        x = x / max(1e-8, float(np.abs(x).max()))
    require(np.isfinite(x).all() and np.std(x) > 1e-4, "blank input")
    v = recognize(m, t, int(bool(a.wav)), torch.tensor(x, device="cuda").reshape(1, -1))
    from end_to_end import language_answer

    raw = torch.tensor(x, device="cuda").reshape(1, -1)
    tag = int(bool(a.wav))
    tok = int(language_answer(m, t, wiring(m, t, [[tag, 0, 0, 0]], panel(tag, raw)))[0])
    if a.calibration:
        from abstain import decide

        policy = json.loads(a.calibration.read_bytes())
        parent = json.loads((a.model / "experiment.json").read_bytes())["model"]
        digit = decide(policy, parent, tag, v[0].tolist(), tok)
        print("Uncertain" if digit is None else str(digit))
        return
    print(
        dict(
            internal=int(v.argmax()),
            language_token=tok,
            agreement=int(v.argmax()) == tok,
            raw_scores=v[0].tolist(),
            warning="Digit-only diagnostic. Agreement cannot establish that an unknown input is a digit.",
        )
    )


if __name__ == "__main__":
    main()
