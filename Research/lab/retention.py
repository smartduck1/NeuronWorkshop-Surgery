"""Exploratory follow-up. Old-domain self-distillation during continual learning."""

from __future__ import annotations

import torch
from bench import clone, execute, metric, schedule, tests
from growth import restrict, widen
from torch.nn import functional as F


def attempt(
    base, data, seed, mode, local, strength, *, return_candidate=False, observe=None
):
    m = widen(base, seed, mode)
    if observe is not None:
        observe(0, m)
    opt = torch.optim.Adam(m.parameters(), lr=0.0006)
    guard = {k: metric(base, data[k + "_guard"]) for k in ("old", "new")}
    best_loss = guard["new"]["nll"]
    best = clone(base)
    best_step = 0
    curve = []
    for step, (x, y) in enumerate(schedule(data, seed, 320, replay=96), 1):
        with torch.no_grad():
            target = F.softmax(base(x[:96]) / 2, dim=-1)
        z = m(x)
        # Only replay items are constrained by the old model.
        kld = F.kl_div(F.log_softmax(z[:96] / 2, dim=-1), target, reduction="batchmean")
        loss = F.cross_entropy(z, y) + strength * 4 * kld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if local:
            restrict(m)
        opt.step()
        if step % 20 == 0:
            if observe is not None:
                observe(step, m)
            v = {k: metric(m, data[k + "_guard"]) for k in ("old", "new")}
            eligible = (
                v["old"]["nll"] <= 1.005 * guard["old"]["nll"]
                and v["old"]["accuracy"] >= guard["old"]["accuracy"] - 0.005
            )
            if eligible and v["new"]["nll"] < best_loss:
                best = clone(m)
                best_step = step
                best_loss = v["new"]["nll"]
            curve.append({"step": step, "eligible": eligible, "guard": v})
    result = {
        "mode": mode,
        "local": local,
        "strength": strength,
        "guard": guard,
        "trace": curve,
        "chosen_step": best_step,
        "test": tests(best, data),
        "last": tests(m, data),
    }
    return (result, best) if return_candidate else result


def run(base, data, seed):
    return {
        key: attempt(base, data, seed, *setting)
        for key, setting in {
            "fixed_plain": ("fixed", False, 0),
            "fixed_anchor": ("fixed", False, 3),
            "split_plain": ("split", True, 0),
            "split_anchor": ("split", True, 3),
            "split_all_anchor": ("split", False, 3),
            "disrupt_anchor": ("disrupt", True, 3),
        }.items()
    }


if __name__ == "__main__":
    execute("retention", run)
