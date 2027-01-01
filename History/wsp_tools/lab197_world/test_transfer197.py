"""Save forecasts before evaluating. Include every family and every clip, full frame, changing and stationary pixels."""

from fit_transfer197 import *
from test_fall197 import group, HOLD
from PIL import Image


def draw(frame, path):
    Image.fromarray(
        (frame.cpu().numpy().clip(0, 1) * 255 + 0.5).astype(np.uint8)
    ).resize((512, 288), Image.Resampling.BILINEAR).save(path)


@torch.no_grad()
def experiment(dest):
    dest.mkdir()
    layer = layer196()
    first = model_at(Fall, "soundfall")
    second = model_at(Temporal, "temporal")
    net = model_at(Transport, "transport")
    v, _, z, keys = dataset()
    x = v[z == 2, :11]
    train = v[z == 0]
    keys = [k for k, mask in zip(keys, z.tolist()) if mask == 2]
    write(
        dest / "sealed.json",
        dict(
            inputs=keys,
            model=sha(WORLD / "transport/weights.safetensors"),
            script=sha(__file__),
            metric="MAE across all channels. Changed pixels use mean RGB change above 10/255 since the final observed frame.",
        ),
    )
    base = x[:, -1:].float() / 255.0

    # Nearest training example from observed video only, using three uniformly sampled frames.
    def embedding(t):
        return F.avg_pool2d(t[:, [0, 5, 10]].float().mean(-1), 4).flatten(1)

    match = torch.cdist(embedding(x), embedding(train)).argmin(-1)
    saved = {}

    def forecast(u, mode):
        ctx = batch_context(layer, first, second, u)
        return torch.cat(
            [
                net(layer, part, tuple(q[i * 24 : (i + 1) * 24] for q in ctx), mode)
                for i, part in enumerate(u.split(24))
            ]
        )

    for key in ["full", "shuffle", "mute", "audio", "no_transport"]:
        saved[key] = forecast(x, key)
    saved["still"] = forecast(x[:, -1:].expand_as(x), "full")
    initial = WORLD / "frames/predictions.safetensors"
    need(
        sha(initial) == read(initial.parent / "summary.json")["source"],
        "old forecast changed",
    )
    saved["first"] = load_file(initial, device="cuda")["predicted"]
    saved["copy"] = base.expand(-1, 3, -1, -1, -1)
    saved["nearest"] = train[match][:, STEPS].float() / 255
    saved["mean_delta"] = (
        base
        + ((train[:, STEPS].float() - train[:, 10:11].float()) / 255.0).mean(
            0, keepdim=True
        )
    ).clamp(0, 1)
    save_file(
        {"predicted": saved["full"].contiguous().cpu()},
        dest / "predictions.safetensors",
    )
    y = v[z == 2][:, STEPS].float() / 255.0
    changed = (y - base).abs().mean(-1) > 10 / 255.0
    past = (x[:, -1:].float() - x[:, -2:-1].float()).abs().mean(-1)
    next_frame = v[z == 2][:, [t + 1 for t in STEPS]].float() / 255.0
    active = (next_frame - y).abs().mean(-1) > 10 / 255.0
    fresh = active & changed & (past <= 10)
    # Particularly hard cases where new activity appears away from previously moving pixels.
    table = {}
    detail = {}
    for key, output in saved.items():
        delta = (output - y).abs().mean(-1) * 255.0
        measure = delta.flatten(1).mean(-1)
        table[key] = dict(
            fresh=float(delta[fresh].mean()),
            mae=float(measure.mean()),
            moving=float(delta[changed].mean()),
            static=float(delta[~changed].mean()),
            at=delta.mean((0, 2, 3)).tolist(),
        )
        detail[key] = measure.tolist()
        log(key, table[key])
    flags = {}
    for cat in HOLD:
        ids = [i for i, k in enumerate(keys) if group(k) == cat]
        flags[cat] = dict(
            n=len(ids), wins=sum(detail["full"][i] < detail["copy"][i] for i in ids)
        )
    write(
        dest / "summary.json",
        dict(
            metrics=table,
            each=detail,
            families=flags,
            changed_fraction=float(changed.float().mean()),
            fresh_fraction=float(fresh.float().mean()),
            source=sha(dest / "predictions.safetensors"),
        ),
    )
    for row in read(WORLD / "revised/examples.json"):
        i = row["index"]
        sub = dest / row["group"]
        sub.mkdir()
        need(keys[i] == row["source"], "clip alignment")
        for j, t in enumerate(STEPS):
            draw(saved["full"][i, j], sub / f"imagine{t}.png")


if __name__ == "__main__":
    experiment(Path(sys.argv[1]))
