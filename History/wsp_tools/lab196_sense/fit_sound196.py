from loop196 import *
from fit_eye196 import random_pose


def impulse(q, movement, e):
    # Offline teacher. The fluid timbre and loudness depend on orientation, motion and strength.
    t = torch.arange(8192, device=q.device)[None, :] / 32000.0
    freq = q.new_tensor(
        [220, 329.63, 440, 554.37, 659.26, 880, 1174.66, 1760, 2217, 3104, 4197, 5352]
    )
    harmonics = torch.sin(2 * torch.pi * freq[:, None] * t) * torch.exp(
        -t * torch.linspace(16, 90, 12, device=q.device)[:, None]
    )
    z = q[:, 2, :]
    bands = torch.cat([z, -z], 1).clamp_min(0).square()
    hi = torch.cat([movement, -movement], 1).clamp_min(0)
    signal = torch.cat([bands, hi * 0.65], 1) @ harmonics
    return signal * e[:, None] * (1 - torch.exp(-t * 1950))


def fit(dest, steps):
    dest.mkdir()
    torch.manual_seed(61183)
    net = Impact().cuda()
    block = layer196()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)

    def sample(n):
        pose = random_pose(n)
        m = torch.rand(n, 3, device="cuda") - 0.5
        e = torch.rand(n, device="cuda") * 0.75 + 0.25
        return pose, m, e, impulse(pose, m, e)

    dev = sample(128)
    for i in range(steps):
        q, m, e, y = sample(64)
        x = net(block, q, m, e)
        loss = F.mse_loss(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i % 300 == 299:
            log(i + 1, float(loss.detach()))
    with torch.no_grad():
        p = net(block, *dev[:3])
        snr = float(
            10 * torch.log10((dev[-1].square().mean()) / F.mse_loss(p, dev[-1]))
        )
    save_file(net.cpu().state_dict(), dest / "weights.safetensors")
    write(
        dest / "lock.json",
        dict(
            seed=61183,
            steps=steps,
            weights=sha(dest / "weights.safetensors"),
            source=sha(__file__),
            development_snr=snr,
        ),
    )
    log("end", snr)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
