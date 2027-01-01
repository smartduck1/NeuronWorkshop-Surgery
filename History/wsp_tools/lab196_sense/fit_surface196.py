"""Three continuous material teachers. Inference does not import this file."""

from surface196 import *


def ink(uv, f, s):
    c = uv.new_tensor(
        [
            [1, 0.26, 0.16],
            [0.08, 0.45, 0.98],
            [1, 0.71, 0.12],
            [0.54, 0.24, 0.98],
            [0.06, 0.85, 0.63],
            [0.98, 0.18, 0.56],
        ]
    )[f]
    x, y = uv.unbind(-1)
    r = uv.norm(dim=-1)
    edge = uv.abs().amax(-1)
    tau = 2 * torch.pi
    line = lambda t, w: torch.sigmoid((w - t.abs()) * 92)
    off = uv.new_tensor([0.995, 0.945, 0.825])
    dark = uv.new_tensor([0.033, 0.058, 0.115])
    a = c * (0.925 + 0.045 * torch.cos(x * tau)[:, None] + 0.04 * y[:, None])
    a = torch.lerp(
        a,
        off,
        (line(r - 0.47, 0.052) + line(r, 0.16) + line(edge - 0.88, 0.026)).clamp(0, 1)[
            :, None
        ],
    )
    stripe = torch.cos(tau * (y * 4 + 0.68 * torch.sin(3 * x) + 0.45 * x))
    b = torch.lerp(c, off, (0.8 * (stripe > 0.24).float())[:, None])
    b = torch.lerp(b, dark, line(edge - 0.88, 0.029)[:, None])
    grid = torch.maximum(torch.cos(x * tau * 4), torch.cos(y * tau * 4))
    pul = (
        line(r - 0.6, 0.026)
        + line(r - 0.37, 0.047)
        + line(r, 0.12)
        + line(edge - 0.9, 0.032)
        + 0.22 * (grid > 0.79)
    ).clamp(0, 1)
    cc = torch.lerp(dark, c, (0.13 + 0.87 * pul)[:, None])
    return torch.where(
        (s == 0)[:, None], a, torch.where((s == 1)[:, None], b, cc)
    ).clamp(0, 1)


def fit(folder, steps):
    folder.mkdir()
    torch.manual_seed(71266)
    net = Material().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)

    def batch(n):
        uv = torch.rand(n, 2, device="cuda") * 2 - 1
        f = torch.randint(6, (n,), device="cuda")
        s = torch.randint(3, (n,), device="cuda")
        return uv, f, s, ink(uv, f, s)

    val = batch(12000)
    for i in range(steps):
        u, f, s, y = batch(3072)
        pred = net(u, f, s)
        loss = F.mse_loss(pred, y) + 0.12 * F.l1_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if i % 500 == 499:
            log(i + 1, float(loss.detach()))
    with torch.no_grad():
        error = float((net(*val[:3]) - val[3]).abs().mean())
    save_file(net.cpu().state_dict(), folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            steps=steps,
            seed=71266,
            weights=sha(folder / "weights.safetensors"),
            mae=error,
            source=sha(__file__),
        ),
    )
    log("mae", error)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
