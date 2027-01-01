"""Replay the stored parent of every cycle at one-update resolution with paired timings."""

from __future__ import annotations

import statistics
from time import perf_counter

import cycles as cy
import torch
from study import PAIR, SEEDS, corpus, read, restore, setup, store


def kernel(x, error, steps, method):
    if method == "fit":
        q = x.double()
        gram = q.T @ q
        reg = 0.001 * gram.diag().mean().clamp_min(1e-9)
        return torch.linalg.solve(
            gram + reg * torch.eye(len(gram)), q.T @ error.double()
        ).float()
    delta = torch.zeros(x.shape[1], error.shape[1], requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.004)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        (x @ delta - error).square().mean().backward()
        opt.step()
    return delta.detach()


def resolution(folder, seed, d):
    record = read(folder / f"cycles/{seed}/results.json")["cycles"]
    base = read(folder / f"history/{seed}/manifest.json")["entries"][0]
    probe = torch.cat([d[tag + "_guard"][::15][:512] for tag in ("old", "new")])
    results = []
    for i, item in enumerate(record):
        s = seed * 1000 + i + 1
        cal = cy.draw(d, s + 141, 256)[:, 1:-1]
        train = cy.draw(d, s + 107, 768)[:, 1:-1]
        stats = {"cycle": i + 1}
        for arm in ("clean", "repeated", "projected"):
            m = restore(folder, base if i == 0 else record[i - 1][arm]["checkpoint"])
            clean, ids = cy.split(m, s)
            shocked, cols, _ = cy.shock(clean, ids, s, cal)
            _, adam = cy.recovery(m, shocked, cols, train, probe, "adam")
            _, fit = cy.recovery(m, shocked, cols, train, probe, "fit")
            shared = adam if arm != "projected" else fit
            by_step = {v["step"]: v for v in shared["curve"]}
            for c in item[arm]["curve"]:
                if abs(by_step[c["step"]]["kl"] - c["kl"]) > 1e-6:
                    raise ValueError("Unexpected replay discrepancy")
            with torch.no_grad():
                full = shocked.hidden(train)
                x = full[:, cols]
                error = m(train) - shocked.b(full)
                error -= error.mean(1, keepdim=True)
            reps = {"fit": [], "adam": []}
            for rep in range(4):
                for method in ["fit", "adam"] if rep % 2 else ["adam", "fit"]:
                    start = perf_counter()
                    delta = kernel(x, error, adam["first_sustained"] or 96, method)
                    elapsed = 1000 * (perf_counter() - start)
                    if not torch.isfinite(delta).all():
                        raise ValueError("Unstable fit")
                    if rep:
                        reps[method].append(elapsed)
            stats[arm] = {
                "adam_steps": adam["first_sustained"],
                "fit_pass": fit["first_sustained"] == 1,
                "initial_kl": adam["curve"][0]["kl"],
                "fit_kl": fit["curve"][1]["kl"],
                "adam_kl": [r["kl"] for r in adam["curve"]],
                "adam_ok": [r["ok"] for r in adam["curve"]],
                "ms": {k: statistics.median(v) for k, v in reps.items()},
            }
        results.append(stats)
    return results


if __name__ == "__main__":
    folder = setup(__doc__)
    data = corpus(folder, pair=PAIR)
    cy.STEPS = tuple(range(97))
    for seed in SEEDS:
        f = folder / f"fine/{seed}.json"
        if not f.exists():
            res = resolution(folder, seed, data)
            store(f, res)
            print(
                seed,
                [(s["repeated"]["adam_steps"], s["clean"]["adam_steps"]) for s in res],
                flush=True,
            )
