"""Treat a rejection as a probability constraint. Never supply a hidden correction."""

from __future__ import annotations

import torch
from bench import clone, execute, metric, tests
from torch.nn import functional as F


def reaction_loss(logits, guesses, votes):
    # Silent events contribute neither a target nor a gradient.
    active = votes != 0
    if not active.any():
        return logits.sum() * 0
    logit = logits[active]
    idx = guesses[active, None]
    yes = logit.gather(1, idx).squeeze(1)
    others = logit.scatter(1, idx, -torch.inf).logsumexp(dim=1)
    return F.softplus(-votes[active].float() * (yes - others)).mean()


@torch.no_grad()
def collect(base, d, seed):
    gen = torch.Generator().manual_seed(seed + 2308)
    a = d["new"][1024 : 1024 + 4096]
    prev = base.hidden(a[:, :-2])
    now = base.hidden(a[:, 1:-1])
    guess = base.b(now).argmax(1)
    votes = torch.where(guess == a[:, -1], 1, -1)
    votes[torch.rand(len(votes), generator=gen) < 0.5] = 0
    shuffled = votes[torch.randperm(len(votes), generator=gen)]
    # Old training contexts only. A separate control can also use their true labels.
    old = d["old"][torch.randint(len(d["old"]), (4096,), generator=gen)]
    hold = base.hidden(old[:, 1:-1])
    return prev, now, guess, votes, shuffled, hold, old[:, -1]


def fit(base, data, seed, bundle, order, delta, anchor, limit, replay=False):
    prev, now, guess, votes, shuffled, hold, old_labels = bundle
    if order == "shuffled":
        votes = shuffled
    m = clone(base)
    w = m.b.weight
    for p in m.parameters():
        p.requires_grad_(p is w)
    # Analyze transitions before the idle update. Only outputs with observed votes qualify.
    importance = (now - prev).abs() if delta else now.abs()
    importance *= (now != 0) & (votes != 0)[:, None]
    sums = torch.zeros_like(w).index_add_(0, guess, importance)
    indices = sums.topk(limit, dim=1).indices
    mask = torch.zeros_like(w, dtype=torch.bool).scatter_(1, indices, True) & (sums > 0)
    if limit == 256:
        mask.fill_(True)
    target = F.softmax(base.b(hold).detach(), dim=-1)
    opt = torch.optim.Adam([w], lr=0.00075)
    gen = torch.Generator().manual_seed(seed + 1701)
    for _ in range(3):
        for i in torch.randperm(len(now), generator=gen).split(128):
            score = reaction_loss(m.b(now[i]), guess[i], votes[i])
            if replay:
                score = (
                    0 if order == "replay_only" else 0.25
                ) * score + F.cross_entropy(m.b(hold[i]), old_labels[i])
            kl = F.kl_div(
                F.log_softmax(m.b(hold[i]), dim=-1), target[i], reduction="batchmean"
            )
            opt.zero_grad(set_to_none=True)
            (score + anchor * kl).backward()
            w.grad.mul_(mask)
            opt.step()
            with torch.no_grad():
                w.clamp_(base.b.weight - 0.04, base.b.weight + 0.04)
    if not torch.equal(w[~mask], base.b.weight[~mask]):
        raise ValueError("A locked connection changed")
    checks = {k: metric(m, data[k + "_guard"]) for k in ("old", "new")}
    eligible = all(
        checks[k]["nll"] <= metric(base, data[k + "_guard"])["nll"] for k in checks
    )
    return {
        "guard": checks,
        "two_domain_guard": eligible,
        "changed_connections": int((w != base.b.weight).sum()),
        "test": tests(m, data),
    }


def run(base, data, seed):
    bundle = collect(base, data, seed)
    return {
        k: fit(base, data, seed, bundle, *args)
        for k, args in {
            "local_delta": ("true", True, 1, 32),
            "local_magnitude": ("true", False, 1, 32),
            "local_shuffle": ("shuffled", True, 1, 32),
            "local_unanchored": ("true", True, 0, 32),
            "full_head": ("true", True, 1, 256),
            "full_shuffle": ("shuffled", True, 1, 256),
        }.items()
    }


if __name__ == "__main__":
    execute("votes", run)
