"""Harder faults and an independent linear algebra control with the same memory budget."""

from __future__ import annotations

import torch
from counterpath import FRESH
from healing import HOLD, HealingRule, Resilient, contact, group, install, ungroup
from stress import compare
from study import corpus, file_hash, read, restore, setup, store


def spectral(E, residual):
    # If k affected rows produce independent error directions, their k encoder
    # columns span the observed column space. A guess must pass residual checks.
    code = E.double()
    delta = residual.double()
    basis, scale, _ = torch.linalg.svd(delta, full_matrices=False)
    rank = (scale > scale[:, :1] * 1e-4 + 2e-6).sum(1)
    out = torch.zeros_like(E.T @ residual)
    touched = torch.zeros(len(delta), 32, 1)
    for i, k in enumerate(rank.tolist()):
        if not 0 < k < code.size(0):
            continue
        basis_i = basis[i, :, :k]
        distance = (code - basis_i @ (basis_i.T @ code)).norm(dim=0)
        ids = distance.argsort()[:k]
        if distance[ids[-1]] > 0.001:
            continue
        match = code[:, ids]
        weight = torch.linalg.lstsq(match, delta[i], driver="gels").solution
        if (match @ weight - delta[i]).norm() > delta[i].norm() * 2e-4 + 1e-5:
            continue
        touched[i, ids] = 1
        out[i, ids] = weight.float()
    return out, touched


class CrossCheck(HealingRule):
    def __init__(self, policy="combined"):
        super().__init__()
        self.policy = policy

    def forward(self, error):
        if self.policy == "linear":
            return spectral(self.code(), error)
        guess, mask = super().forward(error)
        residual = (error - self.code() @ guess).flatten(1).norm(dim=1)
        redo = (residual > error.flatten(1).norm(dim=1) * 0.0003 + 1e-5) | (
            mask.sum((1, 2)) > 5
        )
        if redo.any():
            guess[redo], mask[redo] = spectral(self.code(), error[redo])
        return guess, mask


def new_damage(clean, s):
    rng = torch.Generator().manual_seed(409003 + s)
    w = contact(clean)
    x = group(w)
    rows = torch.rand(x.shape[:2], generator=rng).argsort(1)
    z = torch.randn(x.shape, generator=rng) * 0.016
    for k in (2, 4, 5, 6):
        yield f"random{k}", ungroup(x + z * (rows < k).unsqueeze(2))
    mask = (rows < 3).unsqueeze(2)
    yield "common3", ungroup(x + z[:, :1] * mask)
    yield "dead3", ungroup(x * (~mask))
    yield (
        "heavy_tail",
        ungroup(x + mask * z * torch.rand(*rows.shape, 1, generator=rng).pow(3)),
    )
    partial = torch.randperm(len(w), generator=rng)[:32]
    damaged = w.clone()
    damaged[partial] += ungroup(z)[partial]
    yield "scattered", damaged
    yield "dense", ungroup(x + z * 0.12)


@torch.no_grad()
def run(folder):
    trained = read(folder / "healing/trained.json")
    memory = restore(folder, trained["checkpoint"]).rule
    cfg = folder / "healing/harder-lock.json"
    store(
        cfg,
        {
            "rule": trained["checkpoint"],
            "seeds": HOLD,
            "pair": FRESH[1],
            "methods": ["trained", "linear", "combined"],
            "capacity": 5,
        },
    )
    data = corpus(folder, pair=FRESH[1])
    sample = torch.cat([data[k + "_test"][::8] for k in ("old", "new")])
    x, y = sample[:, 1:-1], sample[:, -1]
    runs = []
    for seed in HOLD:
        record = read(folder / f"cycles/{seed}/results.json")["cycles"]
        for i, stage in enumerate(record):
            clean = restore(folder, stage["repeated"]["checkpoint"])
            ref = clean(x)
            for kind, w in new_damage(clean, seed * 1000 + i):
                row = {"seed": seed, "cycle": i + 1, "fault": kind}
                for key in ("trained", "linear", "combined"):
                    test = Resilient.from_net(clean, memory)
                    if key != "trained":
                        test.rule = CrossCheck(key)
                        test.rule.load_state_dict(memory.state_dict())
                    install(test, w)
                    before = test.b(test.hidden(x))
                    after = test(x)
                    row[key] = {
                        **test.last,
                        **compare(ref, before, after, y),
                        "remaining": float((contact(test) - contact(clean)).norm()),
                    }
                runs.append(row)
        print("Challenge", seed, flush=True)
    store(folder / "healing/harder.json", {"lock": file_hash(cfg), "runs": runs})


if __name__ == "__main__":
    run(setup(__doc__))
