"""Compare widening with disruption, preservation, old-sample replay and local repair."""

from __future__ import annotations

import torch
from bench import Net, clone, execute, metric, schedule, tests
from torch.nn import functional as F

CHECKS = (0, 1, 5, 10, 20, 40, 80, 120, 180, 240, 320)


@torch.no_grad()
def widen(m, seed, mode):
    if mode == "fixed":
        return clone(m)
    with torch.random.fork_rng():
        torch.manual_seed(173 + seed)
        w = Net(320)
        w.embed.load_state_dict(m.embed.state_dict())
        w.a.weight[:256].copy_(m.a.weight)
        w.a.bias[:256].copy_(m.a.bias)
        w.b.weight[:, :256].copy_(m.b.weight)
        w.b.bias.copy_(m.b.bias)
        if mode == "split":
            ids = torch.randperm(256)[:64]
            w.a.weight[256:].copy_(m.a.weight[ids])
            w.a.bias[256:].copy_(m.a.bias[ids])
            w.b.weight[:, ids] = 0.625 * m.b.weight[:, ids]
            w.b.weight[:, 256:].copy_(0.375 * m.b.weight[:, ids])
        elif mode == "disrupt":
            # Random new paths at the empirical scale of the learned weights.
            w.a.weight[256:].normal_(0, m.a.weight.std().item())
            w.b.weight[:, 256:].normal_(0, m.b.weight.std().item())
        else:
            raise ValueError(mode)
    return w.eval()


def restrict(m):
    # Plain Adam with no momentum inherited from the base and no weight decay.
    m.embed.weight.grad = None
    m.b.bias.grad = None
    m.a.weight.grad[:256] = 0
    m.a.bias.grad[:256] = 0
    m.b.weight.grad[:, :256] = 0


def train_variant(base, data, seed, mode, replay, local_steps):
    net = widen(base, seed, mode)
    original = metric(base, data["old_guard"])["nll"]
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    xs = data["old_guard"][:512, 1:-1]
    with torch.no_grad():
        delta = (net(xs) - base(xs)).abs().max().item()
    curve = []

    def record(k):
        curve.append(
            {
                "step": k,
                **{
                    tag: metric(net, data[tag + "_guard"])["nll"]
                    for tag in ("old", "new")
                },
            }
        )

    record(0)
    for step, (x, y) in enumerate(schedule(data, seed, CHECKS[-1], replay=replay), 1):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(x), y).backward()
        if step <= local_steps:
            restrict(net)
        opt.step()
        if step in CHECKS:
            record(step)
    # First observation and sustained recovery are distinct. The last observation alone cannot qualify.
    threshold = original * 1.01
    return {
        "mode": mode,
        "replay": replay,
        "local_steps": local_steps,
        "max_initial_logit_delta": delta,
        "guard_curve": curve,
        "first_within_1pct": next(
            (r["step"] for r in curve if r["old"] <= threshold), None
        ),
        "sustained_within_1pct": next(
            (
                r["step"]
                for i, r in enumerate(curve[:-1])
                if all(s["old"] <= threshold for s in curve[i:])
            ),
            None,
        ),
        "test": tests(net, data),
    }


def run(base, data, seed):
    return {
        key: train_variant(base, data, seed, *values)
        for key, values in {
            "fixed_new": ("fixed", 0, 0),
            "fixed_replay": ("fixed", 96, 0),
            "disrupt_full": ("disrupt", 96, 0),
            "disrupt_local": ("disrupt", 96, 80),
            "disrupt_only": ("disrupt", 96, 320),
            "split_full": ("split", 96, 0),
            "split_local": ("split", 96, 80),
            "split_only": ("split", 96, 320),
            "split_new": ("split", 0, 320),
        }.items()
    }


if __name__ == "__main__":
    execute("growth", run)
