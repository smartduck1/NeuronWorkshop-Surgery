from surface196 import *
from fit_turn196 import angles


def random_pose(n):
    # Haar distributed orientation, no preferred upright axis.
    return frame(torch.randn(n, 6, device="cuda"))


def ready(cls, key, base=SITE):
    path = base / key
    need(
        sha(path / "weights.safetensors") == read(path / "lock.json")["weights"],
        "weight drift",
    )
    net = cls()
    net.load_state_dict(load_file(path / "weights.safetensors"))
    return net.cuda().eval().requires_grad_(False)


def fit(folder, steps):
    folder.mkdir()
    torch.manual_seed(801144)
    block = layer196()
    atlas = ready(Material, "materials").atlas()
    model = Retinal().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0013, weight_decay=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    dev = random_pose(256)
    obs = paint(dev, atlas, torch.arange(256, device="cuda") % 3)
    trace = []
    start = tick()
    write(
        folder / "protocol.json",
        dict(
            model=read(MIND / "experiment.json")["model"],
            material=sha(SITE / "materials/weights.safetensors"),
            seed=801144,
            steps=steps,
            decision="fixed final step",
        ),
    )
    for i in range(steps):
        n = 64
        pose = random_pose(n)
        style = torch.randint(3, (n,), device="cuda")
        bg = torch.rand(n, 3, device="cuda") * 0.15
        light = torch.randn(n, 3, device="cuda") * 0.18 + pose.new_tensor(
            [-0.42, 0.66, 0.55]
        )
        observed = paint(pose, atlas, style, 64, background=bg, light=light)
        observed = (observed + torch.randn_like(observed) * 0.016).clamp(0, 1)
        q = model(block, observed)
        loss = F.smooth_l1_loss(q, pose, beta=0.20)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if (i + 1) % 250 == 0 or i == steps - 1:
            with torch.no_grad():
                error = angles(model(block, obs), dev)
            trace.append(
                dict(
                    step=i + 1,
                    mean=float(error.mean()),
                    median=float(error.median()),
                    p90=float(error.quantile(0.9)),
                    seconds=tick() - start,
                )
            )
            log(trace[-1])
    save_file(model.cpu().state_dict(), folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            weights=sha(folder / "weights.safetensors"),
            trace=trace,
            source=sha(__file__),
        ),
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
