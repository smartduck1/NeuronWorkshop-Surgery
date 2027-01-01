from echo197 import *
from fit_fall197 import dataset, targets


def model_at(cls, name):
    path = WORLD / name
    need(
        sha(path / "weights.safetensors") == read(path / "lock.json")["weights"],
        "frozen branch changed",
    )
    net = cls()
    net.load_state_dict(load_file(path / "weights.safetensors"))
    return net.eval().requires_grad_(False).cuda()


def learn(out, steps):
    out.mkdir()
    torch.manual_seed(46197)
    v, a, z, keys = dataset()
    block = layer196()
    stable = model_at(Fall, "soundfall")
    temporal = Temporal().cuda()

    def data(sub):
        x = v[sub, :11]
        spec, move, en = targets(v[sub], a[sub])
        ref = stable(block, x)
        centered = en - en.mean(-1, keepdim=True)
        peak = en.argmax(1)
        # Blur temporal labels one bin to model audio alignment uncertainty.
        pdf = (
            -abs(peak[:, None] - torch.arange(20, device=x.device)[None]) * 1.25
        ).softmax(-1)
        return x, centered, pdf, move, ref

    x, y, pdf, move, base = data(z == 0)
    u, uy, up, um, known = data(z == 1)
    write(
        out / "protocol.json",
        dict(
            parent=read(SENSE / "experiment.json")["model"],
            training=sha(WORLD / "soundfall/protocol.json"),
            seed=46197,
            steps=steps,
            criterion="validation envelope, time cross entropy and motion loss",
            source=sha(__file__),
        ),
    )
    opt = torch.optim.AdamW(temporal.parameters(), lr=0.0012, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)

    def cost(out, y, t, m, prior):
        v, c, a = out
        return (
            F.smooth_l1_loss(v, y)
            + 0.43 * F.cross_entropy(c, t)
            + 2
            * F.kl_div((prior + 0.7 * a).log_softmax(-1), m, reduction="none")
            .sum(-1)
            .mean()
        )

    best = 1e9
    history = []
    for i in range(steps):
        ids = torch.randint(len(x), (48,), device="cuda")
        length = [6, 9, 11, 11, 11][i % 5]
        inp = x[ids, :length].float()
        inp = (
            inp
            + torch.randn_like(inp)
            * torch.rand((len(inp), 1, 1, 1, 1), device="cuda")
            * 1.3
        )
        loss = cost(temporal(block, inp), y[ids], pdf[ids], move[ids], base[1][ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            temporal.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        scheduler.step()
        if (i + 1) % 40 == 0:
            temporal.eval()
            with torch.no_grad():
                val = float(cost(temporal(block, u), uy, up, um, known[1]))
            if val < best:
                best = val
                which = i + 1
                saved = {
                    k: x.detach().clone().cpu()
                    for k, x in temporal.state_dict().items()
                }
            history.append(dict(step=i + 1, loss=float(loss.detach()), val=val))
            if (i + 1) % 200 == 0:
                log(history[-1])
            temporal.train()
    save_file(saved, out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            trace=history,
            step=which,
            criterion=best,
        ),
    )
    log("selected", which, best)


if __name__ == "__main__":
    learn(Path(sys.argv[1]), int(sys.argv[2]))
