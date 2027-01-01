from transfer197 import *
from fit_echo197 import model_at
from fit_fall197 import dataset


def batch_context(block, first, second, x):
    return tuple(
        torch.cat(p)
        for p in zip(*(context(block, first, second, i) for i in x.split(24)))
    )


def train(out, steps):
    out.mkdir()
    torch.manual_seed(71293)
    block = layer196()
    model = Transport().cuda()
    first = model_at(Fall, "soundfall")
    second = model_at(Temporal, "temporal")
    v, _, z, _ = dataset()
    write(
        out / "protocol.json",
        dict(
            parent=read(SENSE / "experiment.json")["model"],
            seed=71293,
            steps=steps,
            code=[sha(__file__), sha(WORLD / "transfer197.py")],
            criterion="future change versus median prefix plus whole frame",
            sources={
                k: sha(WORLD / k / "weights.safetensors")
                for k in ["soundfall", "temporal"]
            },
        ),
    )

    def data(mask):
        x = v[mask, :11]
        y = v[mask][:, STEPS].float() / 255
        return x, y, batch_context(block, first, second, x)

    x, y, latent = data(z == 0)
    u, b, ctx = data(z == 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)

    def loss(p, t, f):
        anchor = f[:, ::2].float().median(1, keepdim=True).values / 255
        change = (t - anchor).abs().mean(-1)
        err = (p - t).abs().mean(-1)
        return (err * (1 + 45 * change.clamp(max=0.32))).mean() * 100

    best = 1e9
    history = []
    for i in range(steps):
        ix = torch.randint(len(x), (12,), device="cuda")
        f = x[ix]
        t = y[ix]
        a, h = [q[ix] for q in latent]
        if i % 2 == 1:
            f = f.flip(3)
            a = a.flip(3)
            t = t.flip(3)
        err = loss(model(block, f, (a, h)), t, f)
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (i + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                forecast = torch.cat(
                    [
                        model(block, u[j : j + 24], tuple(q[j : j + 24] for q in ctx))
                        for j in range(0, len(u), 24)
                    ]
                )
                val = float(loss(forecast, b, u))
            if val < best:
                best = val
                step = i + 1
                saved = {
                    k: q.detach().cpu().clone() for k, q in model.state_dict().items()
                }
            history.append(dict(step=i + 1, loss=float(err.detach()), val=val))
            log(history[-1])
            model.train()
    save_file(saved, out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(weights=sha(out / "weights.safetensors"), trace=history, step=step),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
