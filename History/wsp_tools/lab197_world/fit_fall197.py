"""Object-family holdout with a sealed camera prefix. Acoustic data is used only for supervision and scoring."""

from fall197 import *
import hashlib

HOLD = ["p_ring", "m_coin", "p_doll"]


def group(k):
    return k.split("/")[3].rsplit("_", 1)[0]


def split(key):
    if group(key) in HOLD:
        return 2
    obj = key.split("/")[3]
    return int(int(hashlib.sha256(("197-" + obj).encode()).hexdigest(), 16) % 6 == 0)


def dataset():
    meta = read(WORLD / "drops/source.json")
    path = WORLD / "drops/clips.npz"
    need(sha(path) == meta["sha"], "source changed")
    f = np.load(path)
    keys = meta["keys"]
    v = torch.tensor(f["video"], device="cuda")
    a = torch.tensor(f["audio"], device="cuda")
    z = torch.tensor([split(k) for k in keys], device="cuda")
    return v, a, z, keys


def targets(v, wave):
    y = wave[:, 6400:12800]
    spec = torch.stft(
        y, 256, 128, window=torch.hann_window(256, device=y.device), return_complex=True
    ).abs()
    mag = F.avg_pool2d(spec[:, None, :, :50], (4, 1)).squeeze(1).clamp_min(0.0001).log()
    energy = y.view(len(y), 20, 320).square().mean(-1).clamp_min(1e-9).sqrt().log()
    motion = (v[:, 12:24:2].float() - v[:, 13:24:2].float()).abs().mean(-1) / 255
    motion = F.avg_pool2d(motion, 4).flatten(2)
    motion = (motion + 0.0008) / (motion + 0.0008).sum(-1, keepdim=True)
    return mag, motion, energy


def losses(z, y):
    s, m, e = z
    a, b, c = y
    spectral = F.smooth_l1_loss(s, a, beta=0.7)
    motion = F.kl_div(m.log_softmax(-1), b, reduction="none").sum(-1).mean()
    envelope = F.smooth_l1_loss(e, c, beta=0.55)
    return spectral + motion * 1.7 + envelope * 0.9


def fit(folder, steps):
    folder.mkdir()
    torch.manual_seed(57211)
    block = layer196()
    v, a, z, keys = dataset()
    x = v[z == 0, :11]
    dev = v[z == 1, :11]
    need(len(x) > 160 and len(dev) > 10, "insufficient split")
    log("split", len(x), len(dev), int((z == 2).sum()))
    train = targets(v[z == 0], a[z == 0])
    valid = targets(v[z == 1], a[z == 1])
    write(
        folder / "protocol.json",
        dict(
            seed=57211,
            steps=steps,
            source=sha(WORLD / "drops/source.json"),
            held=HOLD,
            code=sha(__file__),
            parent=read(SENSE / "experiment.json")["model"],
            criterion="lowest joint objective on validation objects",
            split=z.tolist(),
            selection="all frames fixed. Prefix lengths 6, 9, 11 at 30 fps. Score 400 to 800 ms. Report pre-peak subgroup as well as all recordings.",
        ),
    )
    net = Fall().cuda()
    for f, t in zip([net.sound, net.motion, net.energy], train):
        f.bias.data.copy_((t.mean(0).log() if f is net.motion else t.mean(0)).flatten())
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    trace = []
    best = 1e8
    for i in range(steps):
        ix = torch.randint(len(x), (24,), device="cuda")
        prefix = x[ix, : [6, 9, 11][i % 3]].float()
        prefix = (
            prefix * (torch.rand(len(ix), 1, 1, 1, 1, device="cuda") * 0.12 + 0.94)
        ).clamp(0, 255)
        loss = losses(net(block, prefix), [t[ix] for t in train])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (i + 1) % 60 == 0 or i + 1 == steps:
            net.eval()
            with torch.no_grad():
                score = float(
                    sum(losses(net(block, dev[:, :t]), valid) for t in [6, 9, 11]) / 3
                )
            if score < best:
                best = score
                which = i + 1
                weights = {
                    k: r.detach().cpu().clone() for k, r in net.state_dict().items()
                }
            trace.append(
                dict(step=i + 1, training=float(loss.detach()), validation=score)
            )
            if (i + 1) % 240 == 0:
                log(trace[-1])
            net.train()
    save_file(weights, folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            weights=sha(folder / "weights.safetensors"),
            criterion=best,
            step=which,
            trace=trace,
        ),
    )
    log("chosen", which)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
