from ears196 import *


def inputs():
    chunks = []
    rows = []
    excluded = []
    seen = set()
    speakers = {}
    for key in ["speech", "sounds", "songs"]:
        d = read(SITE / "recordings" / (key + ".json"))
        f = SITE / "recordings" / (key + ".safetensors")
        need(sha(f) == d["sha"], "changed recordings")
        x = load_file(f)["features"]
        for item, v in zip(d["records"], x, strict=True):
            h = item["digest"]
            if h in seen:
                excluded.append(item["key"])
                continue
            seen.add(h)
            if key == "speech":
                speaker = Path(item["key"]).name.split("_nohash_")[0]
                need(
                    speakers.setdefault(speaker, item["split"]) == item["split"],
                    "overlapping speakers",
                )
            rows.append(item)
            chunks.append(v)
    return (
        torch.stack(chunks).cuda(),
        torch.tensor([x["label"] for x in rows], device="cuda"),
        torch.tensor([x["split"] for x in rows], device="cuda"),
        rows,
        excluded,
    )


def target(y):
    t = torch.zeros(len(y), 3, device=y.device)
    t[:, 1] = 0.5 * ((y == 1).float() - (y == 0).float())
    t[:, 0] = 0.5 * ((y == 3).float() - (y == 2).float())
    return t


def report(z, y):
    pred = z.argmax(1)
    outs = []
    for a, b in [(0, 8), (8, 18), (18, 28)]:
        ix = (y >= a) & (y < b)
        outs.append(
            dict(
                n=int(ix.sum()),
                correct=int((pred[ix] == y[ix]).sum()),
                within=int((z[ix, a:b].argmax(1) == y[ix] - a).sum()),
                every=[int(((pred == y) & (y == k)).sum()) for k in range(a, b)],
            )
        )
    return outs


def fit(folder, steps):
    folder.mkdir()
    torch.manual_seed(391964)
    block = layer196()
    x, y, fold, rows, excluded = inputs()
    train = fold == 0
    dev = fold == 1
    write(
        folder / "protocol.json",
        dict(
            parent=read(MIND / "experiment.json")["model"],
            excluded=excluded,
            seed=391964,
            steps=steps,
            choice="highest mean validation accuracy weighted equally across three domains, less validation movement error",
            captures={
                k: sha(SITE / "recordings" / (k + ".json"))
                for k in ["speech", "sounds", "songs"]
            },
        ),
    )
    net = Hearing().cuda()
    net.mu.copy_(x[train].mean(0))
    net.scale.copy_(x[train].std(0).clamp_min(0.002))
    groups = [torch.where(train & (y == k))[0] for k in range(28)]
    need(min(len(g) for g in groups) > 12, "insufficient class coverage")
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.014)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    best = -1e6
    trace = []
    rng = np.random.default_rng(13944)
    banks = [g.cpu().numpy() for g in groups]
    pool = torch.tensor(
        np.stack(
            [
                rng.choice(g, size=(steps, 6 if j < 8 else 3))
                for j, g in enumerate(banks[:8])
            ],
            axis=1,
        ),
        device="cuda",
    ).reshape(steps, -1)
    other = torch.tensor(
        np.stack([rng.choice(g, size=(steps, 3)) for g in banks[8:]], axis=1),
        device="cuda",
    ).reshape(steps, -1)
    pool = torch.cat([pool, other], 1)
    for i in range(steps):
        ix = pool[i]
        feat = x[ix]
        logits, movement = net(block, feat + torch.randn_like(feat) * net.scale * 0.08)
        loss = F.cross_entropy(logits, y[ix], label_smoothing=0.025) + 6.0 * F.mse_loss(
            movement, target(y[ix])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (i + 1) % 100 == 0:
            net.eval()
            with torch.no_grad():
                a, b = net(block, x[dev])
                perf = report(a, y[dev])
                me = float((b - target(y[dev])).norm(dim=1).mean())
                score = sum(v["correct"] / v["n"] for v in perf) / 3 - me
                if score > best:
                    saved = {
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    }
                    best = score
                    chosen = i + 1
                trace.append(dict(step=i + 1, scores=perf, mean_error=me))
                log(i + 1, [v["correct"] for v in perf], me)
            net.train()
    save_file(saved, folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            weights=sha(folder / "weights.safetensors"),
            step=chosen,
            trace=trace,
            code=sha(__file__),
        ),
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
