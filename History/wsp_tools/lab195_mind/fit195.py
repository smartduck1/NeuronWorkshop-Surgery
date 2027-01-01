"""Offline supervision and independent validation for the internal pathway."""

from inner195 import *


def teacher(group, size):
    # The requested relation defines a training reference. Inference never reads these targets.
    base = torch.tensor(
        [
            [[-0.6, 0], [0, 0], [0.6, 0]],
            [[0.6, 0], [0, 0], [-0.6, 0]],
            [[0, -0.61], [0, 0], [0, 0.61]],
            [[0, 0.61], [0, 0], [0, -0.61]],
            [[-0.59, -0.58], [0, 0], [0.59, 0.58]],
            [[-0.59, 0.58], [0, 0], [0.59, -0.58]],
            [[0, -0.49], [-0.51, 0.48], [0.51, 0.48]],
            [[0, 0.49], [-0.51, -0.48], [0.51, -0.48]],
        ],
        device=group.device,
    )[group]
    # A larger outside figure must move inward to keep the outer margin.
    # A centered figure bisects the space between the inner edges.
    radius = base.new_tensor([0.21, 0.26])
    diff = (1 - size[:, :, None]) * radius
    shift = base.sign() * diff
    mid = (
        (base == 0)
        & (base.amin(1, keepdim=True) < 0)
        & (base.amax(1, keepdim=True) > 0)
    )
    return base + shift + mid * shift.sum(1, keepdim=True)


def fold(key):
    f = WORK / "augmented" / (key + ".npz")
    need(sha(f) == read(WORK / "augmented/split.json")[f.name], "bad split")
    q = np.load(f)
    return {k: torch.tensor(q[k], device="cuda") for k in q.files}


def cache(key):
    with safe_open(WORK / "expanded.safetensors", framework="pt") as f:
        need(
            f.metadata()["parent"] == read(PARENT / "experiment.json")["model"]
            and f.metadata()["prompts"] == sha(WORK / "augmented/phrases.json"),
            "capture drift",
        )
        return f.get_tensor(key).cuda()


def artifacts():
    with safe_open(PARENT / "model.safetensors", framework="pt") as f:
        art = {
            k[6:]: f.get_tensor(k).cuda() for k in f.keys() if k.startswith("paint.")
        }
        bg = f.get_tensor("glyph.background").cuda().reshape(1, 4, 1, 1)
    feats = load_file(LAB / "concepts.safetensors", device="cuda")
    return art, feats, bg


def compliance(pos, goal):
    diff = pos - goal
    return diff.abs().amax((1, 2)) <= 0.16


@torch.no_grad()
def validation(net, block, art, reps, key="dev", modes=("live",)):
    d = fold(key)
    text = cache(key)[d["prompt"]]
    glyph = make_content(art, reps, d["shape"], d["color"])
    goal = teacher(d["group"], d["size"])
    results = {}
    for mode in modes:
        for condition in ["steady", "drift"]:
            shift = (
                d["offset"] if condition == "drift" else torch.zeros_like(d["offset"])
            )
            # Use a fixed evaluation batch size and preserve row order.
            parts = []
            for i in range(0, len(text), 48):
                ix = slice(i, i + 48)
                q, _, _ = net(
                    block, text[ix], glyph[ix], d["size"][ix], shift[ix], 2, mode
                )
                parts.append(q)
            plans = torch.cat(parts)
            actual = plans + shift[:, None]
            distances = (
                ((actual - goal[:, None]) * actual.new_tensor([256, 192]))
                .norm(dim=-1)
                .mean(-1)
            )
            ok = torch.stack([compliance(p, goal) for p in actual.unbind(1)], 1)
            results[condition + "_" + mode] = dict(
                count=len(text),
                hits=ok.sum(0).tolist(),
                errors=distances.mean(0).tolist(),
                better=int((distances[:, -1] < distances[:, 0]).sum()),
                wins=int((ok[:, -1] & ~ok[:, 0]).sum()),
                losses=int((~ok[:, -1] & ok[:, 0]).sum()),
                hit_mask=ok.tolist(),
                dist=distances.tolist(),
                planned=plans.tolist(),
            )
    return results


def learn(out, steps=1000):
    out.mkdir()
    torch.manual_seed(19533)
    block = native_block()
    art, reps, bg = artifacts()
    inputs = cache("train")
    d = fold("train")
    net = Inner(inputs.mean(0)).cuda()
    net.background.copy_(bg)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.007)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00009
    )
    protocol = dict(
        model=read(PARENT / "experiment.json")["model"],
        seed=19533,
        augmented=sha(WORK / "augmented/split.json"),
        layers=[19],
        steps=steps,
        criterion="sum of steady and displaced validation errors after two corrections",
        code={k: sha(WORK / k) for k in ["fit195.py", "inner195.py", "language195.py"]},
    )
    write(out / "protocol.json", protocol)
    trace = []
    best = float("inf")
    saved = None
    start = tick()
    for i in range(steps):
        n = 48
        ix = torch.randint(len(inputs), (n,), device="cuda")
        shape = torch.randint(12, (n, 3), device="cuda")
        color = (
            shape * 3
            + torch.tensor([0, 2, 3, 4, 6, 7], device="cuda")[
                torch.randint(6, (n, 3), device="cuda")
            ]
        ) % 8
        glyph = make_content(art, reps, shape, color)
        size = torch.rand((n, 3), device="cuda") * 0.57 + 0.65
        shift = (torch.rand((n, 1, 2), device="cuda") * 2 - 1) * 0.24
        shift[:21].zero_()
        text = net.center + F.dropout(inputs[ix] - net.center, p=0.22, training=True)
        goal = teacher(d["group"][ix], size)
        optimizer.zero_grad(set_to_none=True)
        steps_now = 0 if i < 120 else 2
        q, frames, writes = net(block, text, glyph, size, shift, steps_now)
        loss = F.mse_loss(q[:, 0], goal)
        if steps_now:
            diff = q[:, 1:] + shift[:, None] - goal[:, None]
            loss = loss + 0.65 * diff.square().mean() + diff[:, -1].square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 2.0, error_if_nonfinite=True
        )
        optimizer.step()
        schedule.step()
        if (i + 1) % 100 == 0 or i == steps - 1:
            net.eval()
            r = validation(net, block, art, reps)
            val = sum(v["errors"][-1] for v in r.values())
            if i >= 120 and val < best:
                best = val
                saved = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                }
                which = i + 1
            row = dict(
                step=i + 1,
                loss=float(loss.detach()),
                norm=float(norm),
                dev={k: v["errors"] for k, v in r.items()},
                elapsed=tick() - start,
            )
            trace.append(row)
            log(row)
            net.train()
    need(saved is not None, "no stable checkpoint")
    file = out / "inner.safetensors"
    save_file(
        saved,
        file,
        metadata={"parent": protocol["model"], "block": "19", "step": str(which)},
    )
    write(
        out / "locked.json",
        dict(
            weights=sha(file),
            chosen=which,
            trace=trace,
            protocol=sha(out / "protocol.json"),
        ),
    )
    log("frozen", which)


if __name__ == "__main__":
    learn(Path(sys.argv[1]), *map(int, sys.argv[2:]))
