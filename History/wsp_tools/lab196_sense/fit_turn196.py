"""Supervised dynamics using analytical rotations only as the training teacher and evaluation reference."""

from links196 import *


def teacher(command):
    x, y, z = (command * torch.pi).unbind(-1)
    blank = torch.zeros_like(x)
    k = torch.stack([blank, -z, y, z, blank, -x, -y, x, blank], -1).view(-1, 3, 3)
    return torch.linalg.matrix_exp(k)


def angles(p, q):
    rel = p @ q.transpose(-1, -2)
    diff = rel - rel.transpose(-1, -2)
    return torch.rad2deg(
        torch.atan2(
            diff.norm(dim=(-2, -1)) / 2**0.5, rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
        )
    )


def commands(n):
    axis = F.normalize(torch.randn(n, 3, device="cuda"), dim=-1)
    axis[: n // 2] = F.one_hot(torch.randint(3, (n // 2,), device="cuda"), 3).float()
    return axis * torch.empty(n, 1, device="cuda").uniform_(-1, 1)


def fit(dest, steps):
    dest.mkdir()
    seed = 697161
    torch.manual_seed(seed)
    net = Turn().cuda()
    block = layer196()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000022)
    write(
        dest / "protocol.json",
        dict(
            parent=read(MIND / "experiment.json")["model"],
            seed=seed,
            steps=steps,
            criterion="fixed final update",
            script=sha(__file__),
        ),
    )
    dev = commands(256)
    ref = teacher(dev)
    hist = []
    start = tick()
    for i in range(steps):
        x = commands(80)
        x[60:] *= 0.1
        truth = teacher(x)
        q = net(block, x)
        err = (q - truth).square().mean((-1, -2))
        loss = (err / (0.12 + x.norm(dim=1))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if (i + 1) % 250 == 0 or i == steps - 1:
            with torch.no_grad():
                a = angles(net(block, dev), ref)
            hist.append(
                dict(
                    step=i + 1,
                    mean=float(a.mean()),
                    p95=float(a.quantile(0.95)),
                    elapsed=tick() - start,
                )
            )
            log(hist[-1])
    save_file(net.cpu().state_dict(), dest / "weights.safetensors")
    write(
        dest / "lock.json", dict(weights=sha(dest / "weights.safetensors"), trace=hist)
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
