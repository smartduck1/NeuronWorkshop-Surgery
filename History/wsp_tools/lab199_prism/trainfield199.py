"""Synthetic supervision only. Training samples individual rays and never saves or retrieves reference images."""

from base199 import *
from field199 import *
from safetensors.torch import save_file


def studio(n, device):
    labels = torch.randint(3, (2, n), device=device)
    cls, pal = F.one_hot(labels, 3).float()
    noise = torch.rand(n, 4, device=device) * 2 - 1
    noise[:, 0] *= 0.87
    noise[:, 1] = noise[:, 1] * 0.16 + 0.24
    c = torch.cat([cls, pal, noise], 1)
    q = torch.rand(n, 2, device=device) * 2 - 1
    q[:, 0] *= 1.76
    u, v = q.T
    dx = u - noise[:, 0]
    dy = v - noise[:, 1]
    k = noise[:, 2]
    z = noise[:, 3]
    r = (dx * dx + dy * dy + 0.00001).sqrt()
    theta = torch.atan2(dy, dx)
    a = dy + dx * k * 0.42
    ell = (dx * dx + 12 * a * a + 0.00001).sqrt()

    def clip(x):
        return x.clamp(0, 1)

    def ramp(x, t, s=0.015):
        return ((x - t) / s).sigmoid()

    def mix(x, y, r):
        return torch.lerp(x, y, clip(r))

    def vec(x):
        return torch.tensor(x, device=device)

    sky = pal @ vec([[0.99, 0.35, 0.12], [0.09, 0.68, 0.85], [0.76, 0.16, 0.65]])
    shine = pal @ vec([[1.0, 0.89, 0.48], [0.45, 1.0, 0.94], [1.0, 0.63, 0.72]])
    dark = pal @ vec([[0.11, 0.052, 0.16], [0.013, 0.07, 0.21], [0.12, 0.025, 0.24]])
    # Scalar light, depth and color mixing, shared across three synthetic curricula.
    valley = 0.79 - 0.54 * v - 0.19 * dx.abs() + z * 0.08
    valley += 0.21 * torch.exp(-2 * r)
    valley += 0.025 * torch.sin(v * 113 + torch.sin(u * 6)) + 0.023 * torch.cos(
        u * 6 + v * 18
    )
    valley = mix(valley, 1.56 - 0.3 * r, 1 - ramp(r, 0.152 + 0.03 * z, 0.004))
    for j in range(4):
        xx = u * (1 + j * 0.34)
        h = (
            0.12
            + (
                0.15 * torch.sin(xx * 4 + j * 2.7 + k * 1.3)
                + 0.056 * torch.cos(xx * 8 + j)
                + 0.033 * torch.sin(xx * 17 - z)
                + 0.016 * torch.cos(xx * 41)
            )
            - 0.139 * j
            + 0.08 * dx.abs()
        )
        valley = mix(
            valley,
            0.65 - 0.165 * j - 0.08 * dx.abs() + 0.08 * (h - v),
            ramp(h, v, 0.008),
        )
    water = (
        0.49
        + 0.44 * (v + 0.47)
        - 0.13 * dx.abs()
        + 0.087 * torch.sin(121 * v + 2 * torch.cos(11 * u))
    )
    water += torch.exp(-dx.abs() * 5) * (0.5 + 0.19 * torch.sin(v * 81 + u * 5))
    valley = mix(valley, water, ramp(-0.475, v, 0.005))
    # Planetary limb and narrow rings.
    radius = 0.45 + z * 0.073
    cloud = (
        0.036
        + 0.14 * torch.exp(-2 * r)
        + 0.09 * torch.exp(-3 * a.abs())
        + 0.23 * torch.exp(-14 * (r - radius).abs())
    )
    orb = (
        0.39
        + 0.5 * (-dx + 0.64 * dy)
        + 0.18 * torch.sin(19 * a + z)
        + 0.06 * torch.sin(a * 53 + 2 * torch.sin(dx * 6))
    )
    orb += 0.7 * torch.exp(-33 * (r - radius).abs())
    planet = mix(cloud, orb, 1 - ramp(r, radius, 0.004))
    ring = (ramp(ell, 0.62, 0.009) - ramp(ell, 1.06, 0.009)) * (1 - ramp(r, 0.97, 0.01))
    visible = 1 - (1 - ramp(r, radius, 0.004)) * ramp(a, 0, 0.004)
    radiance = 0.91 + 0.29 * torch.sin(ell * 75) + 0.19 * torch.cos(ell * 146)
    planet = mix(planet, radiance, ring * visible)
    # A continuous family of folded stripes and spirals.
    phase = (
        6 * theta + 9 * torch.log(r + 0.08) + k * 3 + 0.55 * torch.sin(theta * 3 + z)
    )
    along = phase + 2.4 * torch.sin(r * 6 + z)
    line = 0.5 + 0.5 * torch.cos(along)
    spiral = (
        0.1
        + 0.59 * line
        + 0.64 * line.pow(11)
        + 0.28 * (0.5 + 0.5 * torch.sin(along * 4)).pow(8)
    )
    spiral *= (1.23 - 0.59 * r).clamp(0.1, 1.2)
    spiral += 0.06 * torch.sin(64 * r + theta * 7) + 0.47 * torch.exp(-9 * r)
    light = (
        (torch.stack([valley, planet, spiral], 1) * cls).sum(1).clamp(0, 1.58)[:, None]
    )
    tint = torch.lerp(dark * 0.43, sky, (light / 0.87).clamp(0, 1))
    tint = torch.lerp(tint, shine, ((light - 0.70) / 0.48).clamp(0, 1))
    tint = torch.lerp(tint, torch.ones_like(shine), ((light - 1.16) / 0.35).clamp(0, 1))
    return q, c, tint


def train(out, steps=4800):
    torch.manual_seed(398440)
    out.mkdir()
    model = Field().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0024)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00014)
    write(
        out / "protocol.json",
        dict(
            steps=steps,
            seed=398440,
            source=sha(__file__),
            field=sha(STUDY / "field199.py"),
        ),
    )
    for i in range(steps):
        xy, c, t = studio(8192, "cuda")
        pred = model(xy, c)
        diff = (pred - t).abs()
        loss = (diff + diff.square() * 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if i % 500 == 0:
            print(i, float(diff.detach().mean()), flush=True)
    need(torch.isfinite(loss), "invalid field")
    save_file(model.cpu().state_dict(), out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            training=sha(out / "protocol.json"),
            final_error=float(diff.detach().mean()),
        ),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
