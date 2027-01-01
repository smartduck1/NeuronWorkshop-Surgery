from revise197 import *
from fit_future197 import batch_context, dataset, model_at


@torch.no_grad()
def proposals(block, planes, x):
    sound, temporal, original, advanced = planes
    c = batch_context(block, sound, temporal, x)

    def run(net):
        return torch.cat(
            [
                net(block, x[i : i + 12], tuple(j[i : i + 12] for j in c))
                for i in range(0, len(x), 12)
            ]
        )

    return x, run(original), run(advanced), *c


def planes_at():
    return [
        model_at(cls, key)
        for cls, key in [
            (Fall, "soundfall"),
            (Temporal, "temporal"),
            (Future, "future"),
            (Transport, "transport"),
        ]
    ]


def infer(net, data, ids):
    x, a, b, c, d = [t[ids] for t in data]
    return net(x, a, b, (c, d))


def fit(dest, steps):
    dest.mkdir()
    torch.manual_seed(761973)
    block = layer196()
    planes = planes_at()
    v, _, z, _ = dataset()
    write(
        dest / "protocol.json",
        dict(
            parent=read(SENSE / "experiment.json")["model"],
            seed=761973,
            steps=steps,
            code=sha(__file__),
            sources={
                k: sha(WORLD / k / "weights.safetensors")
                for k in ["soundfall", "temporal", "future", "transport"]
            },
            criterion="average per frame absolute error with additional weight for motion",
        ),
    )
    data = proposals(block, planes, v[z != 2, :11])
    target = v[z != 2][:, STEPS].float() / 255
    train = torch.where(z[z != 2] == 0)[0]
    valid = torch.where(z[z != 2] == 1)[0]
    net = Revision().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)

    def loss(ix):
        output, _ = infer(net, data, ix)
        y = target[ix]
        weight = (y - data[0][ix, -1:].float() / 255).abs().mean(-1)
        return (
            (output - y).abs().mean(-1) * (1 + 4 * weight.clamp(max=0.25))
        ).mean() * 100

    best = 1e8
    history = []
    for i in range(steps):
        ix = train[torch.randint(len(train), (8,), device="cuda")]
        err = loss(ix)
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (i + 1) % 50 == 0:
            with torch.no_grad():
                val = sum(float(loss(ix)) * len(ix) for ix in valid.split(8)) / len(
                    valid
                )
            if val < best:
                best = val
                step = i + 1
                saved = {
                    k: q.detach().cpu().clone() for k, q in net.state_dict().items()
                }
            history.append(dict(step=i + 1, validation=val, loss=float(err.detach())))
            log(history[-1])
    save_file(saved, dest / "weights.safetensors")
    write(
        dest / "lock.json",
        dict(weights=sha(dest / "weights.safetensors"), trace=history, step=step),
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
