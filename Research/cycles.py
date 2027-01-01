"""Five successive width changes. Match shock size and distinguish practice from added capacity."""

from __future__ import annotations

import torch
from study import PAIR, SEEDS, corpus, freeze, predict, read, restore, setup, store
from torch.nn import functional as F

# isort: split
from bench import Net, clone, schedule, tests

STEPS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96)
N = 32
TARGET = 0.06


def kl(teacher, trial):
    return F.kl_div(trial.log_softmax(1), teacher.softmax(1), reduction="batchmean")


def draw(d, seed, size):
    g = torch.Generator().manual_seed(seed)
    return torch.cat(
        [d[k][torch.randint(len(d[k]), (size,), generator=g)] for k in ("old", "new")]
    )


@torch.no_grad()
def split(parent, s):
    n = parent.a.out_features
    with torch.random.fork_rng():
        torch.manual_seed(s)
        ids = torch.randperm(n)[:N]
        m = Net(n + N)
    m.embed.load_state_dict(parent.embed.state_dict())
    m.a.weight.copy_(torch.cat([parent.a.weight, parent.a.weight[ids]]))
    m.a.bias.copy_(torch.cat([parent.a.bias, parent.a.bias[ids]]))
    m.b.bias.copy_(parent.b.bias)
    m.b.weight[:, :n].copy_(parent.b.weight)
    m.b.weight[:, ids] = parent.b.weight[:, ids] * 0.625
    m.b.weight[:, n:] = parent.b.weight[:, ids] * 0.375
    return m.eval(), ids


@torch.no_grad()
def shock(clean, ids, s, cal):
    disturbed = clone(clean)
    g = torch.Generator().manual_seed(s + 4781)

    def noise(w):
        return torch.randn(w.shape, generator=g)

    w = disturbed.a.weight[-N:]
    w.add_(noise(w) * clean.a.weight.std() * 0.025)
    u = disturbed.b.weight[:, -N:]
    source = clean.b.weight[:, -N:]
    direction = noise(source)
    cols = torch.cat(
        [ids, torch.arange(clean.a.out_features - N, clean.a.out_features)]
    )
    ref = clean(cal)
    h = disturbed.hidden(cal)
    a = 0.0
    b = 0.01

    def place(t):
        u.copy_(source + t * direction)
        return kl(ref, disturbed.b(h)).item()

    if place(0) >= TARGET:
        raise ValueError("Incoming change outside calibration range")
    while place(b) < TARGET and b < 4:
        b *= 2
    for _ in range(18):
        c = (a + b) / 2
        if place(c) < TARGET:
            a = c
        else:
            b = c
    damage = place(b)
    if abs(damage - TARGET) > 0.0001:
        raise ValueError("Cannot match shock")
    return disturbed, cols, damage


def recovery(parent, noisy, cols, train, probe, solver):
    # Fixed activations enable a local fit on the two sides of each split.
    with torch.no_grad():
        target = parent(train)
        v = parent(probe[:, 1:-1])
        t = noisy.hidden(train)
        x = t[:, cols]
        v_in = noisy.hidden(probe[:, 1:-1])
        f = v_in[:, cols]
        start = noisy.b(v_in)
        error = target - noisy.b(t)
        error -= error.mean(1, keepdim=True)
        original = [
            float(F.cross_entropy(z, y))
            for z, y in zip(v.chunk(2), probe[:, -1].chunk(2), strict=True)
        ]
        initial = kl(v, start).item()
    curve = []

    def record(step, delta):
        with torch.no_grad():
            now = start + f @ delta
            divergence = kl(v, now).item()
            losses = [
                float(F.cross_entropy(z, y))
                for z, y in zip(now.chunk(2), probe[:, -1].chunk(2), strict=True)
            ]
            curve.append(
                {
                    "step": step,
                    "kl": divergence,
                    "losses": losses,
                    "ok": bool(
                        divergence <= initial * 0.10
                        and all(
                            b <= a * 1.01 for a, b in zip(original, losses, strict=True)
                        )
                    ),
                }
            )

    delta = torch.zeros(len(cols), 128)
    record(0, delta)
    if solver == "fit":
        # Ridge multiplier is fixed in advance. No probe targets in the solve.
        q = x.double()
        gram = q.T @ q
        penalty = 0.001 * gram.diag().mean().clamp_min(1e-9)
        delta = torch.linalg.solve(
            gram + penalty * torch.eye(len(cols)), q.T @ error.double()
        ).float()
        record(1, delta)
    elif solver == "adam":
        delta.requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=0.004)
        for step in range(1, 97):
            opt.zero_grad(set_to_none=True)
            (x @ delta - error).square().mean().backward()
            opt.step()
            if step in STEPS:
                record(step, delta)
    else:
        raise ValueError(solver)
    recovered = clone(noisy)
    with torch.no_grad():
        recovered.b.weight[:, cols] += delta.detach().T
        direct = recovered(probe[:, 1:-1])
        if not torch.allclose(direct, start + f @ delta, atol=1e-4, rtol=1e-4):
            raise ValueError(
                "A real forward pass disagrees with cached-state prediction"
            )
    first = next(
        (
            c["step"]
            for i, c in enumerate(curve)
            if c["ok"]
            and all(d["ok"] for d in curve[i:])
            and (solver == "fit" or i < len(curve) - 1)
        ),
        None,
    )
    return recovered, {
        "procedure": solver,
        "first_sustained": first,
        "pre": original,
        "curve": curve,
    }


def adapt(m, base, d, s):
    opt = torch.optim.Adam(m.parameters(), lr=0.0006)
    for x, y in schedule(d, s, 64, replay=96):
        with torch.no_grad():
            prior = F.softmax(base(x[:96]) / 2, dim=-1)
        z = m(x)
        loss = F.cross_entropy(z, y) + 12 * F.kl_div(
            F.log_softmax(z[:96] / 2, dim=-1), prior, reduction="batchmean"
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m


def trial(folder, base, d, seed):
    arms = {k: clone(base) for k in ("fixed", "clean", "repeated", "projected")}
    probe = torch.cat([d[tag + "_guard"][::15][:512] for tag in ("old", "new")])
    results = []
    for cycle in range(1, 6):
        s = seed * 1000 + cycle
        cal = draw(d, s + 141, 256)[:, 1:-1]
        sample = draw(d, s + 107, 768)[:, 1:-1]
        step = {"cycle": cycle}
        for arm, parent in arms.items():
            info = {}
            if arm == "fixed":
                m = parent
            else:
                clean, ids = split(parent, s)
                err = (predict(parent, cal) - predict(clean, cal)).abs().max().item()
                if err > 0.0001:
                    raise ValueError("Split changed logits unexpectedly")
                disturbed, cols, damage = shock(clean, ids, s, cal)
                fitted, info = recovery(
                    parent,
                    disturbed,
                    cols,
                    sample,
                    probe,
                    "fit" if arm == "projected" else "adam",
                )
                info.update(split_max=err, calibrated_kl=damage)
                # In the clean arm the temporary challenge is discarded after measuring it.
                m = clean if arm == "clean" else fitted
            m = adapt(m, base, d, s)
            arms[arm] = m
            step[arm] = {
                **info,
                "test": tests(m, d),
                "checkpoint": freeze(folder, m, f"cycles/{seed}/{arm}-{cycle}"),
            }
        results.append(step)
        print(
            "cycle",
            seed,
            cycle,
            *(step[k]["first_sustained"] for k in ("repeated", "clean", "projected")),
            flush=True,
        )
    return {"seed": seed, "cycles": results}


def run(folder):
    d = corpus(folder, pair=PAIR)
    for seed in SEEDS:
        record = folder / f"cycles/{seed}/results.json"
        if record.exists():
            continue
        ref = read(folder / f"history/{seed}/manifest.json")
        base = restore(folder, ref["entries"][0])
        store(record, trial(folder, base, d, seed))


if __name__ == "__main__":
    run(setup(__doc__))
