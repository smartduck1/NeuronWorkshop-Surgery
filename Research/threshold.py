"""Constrained learning of rectified output corrections. Ordinary neural layers at inference."""

from __future__ import annotations

import numpy as np
import torch
from local_repair import ADDED, NEW_PAIR
from repairs import Extended, both, old_models, windows
from scipy.optimize import minimize
from study import (
    BLIND,
    PAIR,
    SEEDS,
    corpus,
    file_hash,
    freeze,
    predict,
    read,
    restore,
    setup,
    store,
)
from torch import nn

LAST_PAIR = ("edgeworth-parents", "shakespeare-hamlet")
BIAS = 0.35


class Rectified(Extended):
    def __init__(self):
        super().__init__(320 + ADDED, 32)
        self.b = nn.Linear(320, 128)
        self.c = nn.Linear(ADDED, 128)

    def forward(self, x):
        features = self.hidden(x)
        return self.b(features[:, :320]) + torch.relu(self.c(features[:, 320:]))


def constrained(h, base, y, mean, offset=BIAS):
    """Fit output-specific inequalities. No case-specific parameter survives export."""
    X = h.astype(np.float64) - mean
    n, labels = base.shape
    target = base.max(1) + 0.030
    true = base[np.arange(n), y]
    # For confident and already-correct decisions a nonnegative correction suffices.
    runner = base.copy()
    runner[np.arange(n), y] = -np.inf
    required = runner.max(1) - true + 0.030
    bound = np.where(required > 0, target, true)
    success = np.zeros((labels, X.shape[1]))
    active = []
    for c in range(labels):
        pos = (y == c) & (required > 0)
        if not pos.any():
            continue
        rhs = bound - base[:, c] - 0.010 + offset
        rhs[pos] = bound[pos] - true[pos] + offset
        select = pos.copy()
        for iteration in range(32):
            ids = np.flatnonzero(select)
            sign = np.where(pos[ids], 1.0, -1.0)
            rows = X[ids] * sign[:, None]
            norm = np.linalg.norm(rows, axis=1)
            if (norm <= 1e-10).any():
                raise ValueError("No live path to this class")
            A = rows / norm[:, None]
            d = rhs[ids] * sign / norm
            G = A @ A.T

            def dual(alpha, g=G, b=d):
                p = g @ alpha
                return 0.5 * (alpha @ p) - alpha @ b, p - b

            res = minimize(
                dual,
                np.zeros(len(d)),
                method="L-BFGS-B",
                jac=True,
                bounds=[(0, None)] * len(d),
                options={"maxiter": 350, "ftol": 1e-14, "gtol": 1e-10},
            )
            w = res.x @ A
            vals = X @ w
            if (vals[pos] < rhs[pos] - 0.003).any():
                raise ValueError("Unreached positive margin")
            bad = (y != c) & (vals > rhs + 0.002)
            if not bad.any():
                success[c] = w
                active.append(
                    {
                        "code": c,
                        "lower": int(pos.sum()),
                        "upper": int((select & ~pos).sum()),
                        "cuts": iteration,
                    }
                )
                break
            if (bad & ~select).any():
                select |= bad
            else:
                raise ValueError("Unresolved rival")
        else:
            raise ValueError("No feasible certificate found")
    return success, -offset - success @ mean, active


@torch.no_grad()
def fit(folder, seed):
    orig, base = old_models(folder, seed)
    u = read(folder / f"local/{seed}/results.json")["checkpoint"]
    expanded = restore(folder, u)
    x, y = windows(folder, PAIR, 32)
    ref, _ = windows(folder, PAIR, 32, "calibration")
    previous = predict(expanded, x)
    old = predict(orig, x[:, -16:])
    anchored = predict(base, x[:, -16:])
    required = previous.argmax(1) == y
    net = Rectified().eval()
    net.embed.load_state_dict(expanded.embed.state_dict())
    net.a.load_state_dict(expanded.a.state_dict())
    net.b.load_state_dict(base.b.state_dict())
    h = net.hidden(x[required])[:, 320:].numpy()
    mu = net.hidden(ref)[:, 320:].numpy().mean(0, dtype=np.float64)
    w, b, stats = constrained(
        h, anchored[required].numpy().astype("float64"), y[required].numpy(), mu
    )
    net.c.weight.copy_(torch.from_numpy(w))
    net.c.bias.copy_(torch.from_numpy(b))
    ckpt = freeze(folder, net, f"rectified/{seed}/checkpoint")
    ckpt.update(context=32, kind="rectified")
    m = restore(folder, ckpt)
    batches = {}
    for batch in (1024, 31, 1):
        z = predict(m, x, batch)
        missing = int((required & (z.argmax(1) != y)).sum())
        if missing:
            raise ValueError("Protected decision failed in native precision")
        batches[str(batch)] = both(old, anchored, z, y)
    return {
        "checkpoint": ckpt,
        "seed": seed,
        "batches": batches,
        "kept": int(required.sum()),
        "constraints": stats,
    }


def run(folder):
    corpus(folder, pair=PAIR)
    ledger = read(folder / "evaluation/local-lock.json")["models"]
    for seed in SEEDS:
        dest = folder / f"rectified/{seed}/results.json"
        if not dest.exists():
            store(dest, fit(folder, seed))
        r = read(dest)
        ledger[str(seed)]["rectified"] = r["checkpoint"]
        print(seed, r["kept"], "retained", flush=True)
    lock = folder / "evaluation/rectified-lock.json"
    store(
        lock, {"pairs": [BLIND, NEW_PAIR, LAST_PAIR], "models": ledger, "offset": BIAS}
    )
    scores = {}
    for pair in (BLIND, NEW_PAIR, LAST_PAIR):
        group = {}
        for seed, choices in ledger.items():
            obs = {}
            for name, ckpt in choices.items():
                x, y = windows(folder, pair, ckpt.get("context", 16))
                obs[name] = predict(restore(folder, ckpt), x)
            group[seed] = {
                name: both(obs["original"], obs["anchor"], v, y)
                for name, v in obs.items()
            }
        scores["+".join(pair)] = group
    store(
        folder / "evaluation/rectified.json",
        {"lock": file_hash(lock), "results": scores},
    )


if __name__ == "__main__":
    run(setup(__doc__))
