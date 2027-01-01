"""Synthetic reactions to a fixed proposal stream. Ground truth creates votes only."""

from __future__ import annotations

import torch
from bench import clone, execute, metric, tests
from zone import ActiveZone


@torch.no_grad()
def run(base, data, seed):
    # Same initial model output and reaction opportunities for every policy.
    rng = torch.Generator().manual_seed(seed + 2308)
    sequence = data["new"][1024 : 1024 + 4096]
    previous = base.hidden(sequence[:, :-2])
    current = base.hidden(sequence[:, 1:-1])
    guessed = base.b(current).argmax(1)
    votes = torch.where(guessed == sequence[:, -1], 1, -1)
    votes[torch.rand(len(sequence), generator=rng) < 0.5] = 0
    shuffled = votes[torch.randperm(len(votes), generator=rng)]
    raw = {}
    for key, reaction, weak, delta, rescue in [
        ("silent_only", torch.zeros_like(votes), 0.125, True, 8),
        ("shuffle", shuffled, 0.0, True, 8),
        ("feedback", votes, 0.0, True, 8),
        ("weak_silence", votes, 0.125, True, 8),
        ("magnitude", votes, 0.0, False, 8),
        ("no_rescue", votes, 0.0, True, 0),
    ]:
        model = clone(base)
        z = ActiveZone(
            model.b.weight, seed=seed, silent=weak, delta=delta, rescue=rescue
        )
        total = 0
        for start in range(0, len(sequence), 64):
            s = slice(start, start + 64)
            receipt = z.update(previous[s], current[s], guessed[s], reaction[s])
            total += receipt["rescued"]
        model.b.weight.copy_(z.weight)
        raw[key] = {
            "votes": {
                "up": int((reaction > 0).sum()),
                "down": int((reaction < 0).sum()),
                "silent": int((reaction == 0).sum()),
            },
            "rescued": total,
            "changed_connections": int((z.weight != z.base).sum()),
            "max_weight_delta": float((z.weight - z.base).abs().max()),
            "two_domain_guard": all(
                metric(model, data[k + "_guard"])["nll"]
                <= metric(base, data[k + "_guard"])["nll"]
                for k in ("old", "new")
            ),
            "test": tests(model, data),
        }
    return raw


if __name__ == "__main__":
    execute("feedback", run)
