"""Fit a minimum-movement readout to a known repair panel. No test-time lookup or routing."""

from __future__ import annotations

import zipfile

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from study import (
    PAIR,
    SEEDS,
    corpus,
    freeze,
    panels,
    predict,
    read,
    restore,
    setup,
    store,
)
from torch import nn
from trace_chain import reserve

# isort: split
from bench import Net, clone

MARGIN = 0.012
CONTEXTS = (16, 32, 64, 128)


def windows(folder, pair, size, part="repair"):
    samples = []
    with zipfile.ZipFile(folder / "gutenberg.zip") as z:
        for name in pair:
            raw = z.read(f"gutenberg/{name}.txt").replace(b"\r\n", b"\n")
            v = (
                torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                .long()
                .clamp_max_(127)
            )
            # A strict prefix ending immediately before each target. No case ID or book marker.
            if part == "repair":
                w = v[-8192 + 17 - size :].unfold(0, size + 1, 1)
            elif part == "calibration":
                w = v[:-16384].unfold(0, size + 1, 1)
                w = w[torch.linspace(0, len(w) - 1, 4096).long()]
            else:
                raise ValueError(part)
            samples.append(w)
    result = torch.cat(samples)
    return result[:, :-1], result[:, -1]


class Extended(Net):
    def __init__(self, width, context):
        super().__init__(width)
        if context % 16 or width % (context // 16):
            raise ValueError("Need complete context blocks")
        self.a = nn.Linear(context * 16, width)


@torch.no_grad()
def extend(original, context):
    if context == 16:
        return clone(original)
    n = original.a.out_features
    m = Extended(n * (context // 16), context)
    m.embed.load_state_dict(original.embed.state_dict())
    m.a.weight.copy_(
        torch.block_diag(*[original.a.weight for _ in range(context // 16)])
    )
    m.a.bias.copy_(original.a.bias.repeat(context // 16))
    m.b.weight.zero_()
    m.b.weight[:, -n:].copy_(original.b.weight)
    m.b.bias.copy_(original.b.bias)
    return m.eval()


def constant(x):
    return torch.cat([x, torch.ones(len(x), 1)], dim=1)


def fit_margins(h, base, y, reference, margin=MARGIN):
    """Minimize expected squared logit change subject to all active class inequalities.

    Whiten features using calibration-only contexts. Use the dual to avoid a dense
    matrix of shape (cases x classes, features x classes). Add rivals until all pass.
    """
    from scipy.linalg import solve_triangular

    if len(y) != len(h) or h.ndim != 2 or not len(h) or not np.isfinite(h).all():
        raise ValueError("Bad features")
    q = reference.astype(np.float64)
    gram = (q.T @ q) / len(q)
    ridge = max(1e-8, np.trace(gram) / len(gram) * 0.08)
    L = np.linalg.cholesky(gram + ridge * np.eye(len(gram)))
    Z = solve_triangular(L, h.T, lower=True, check_finite=False).T
    norm = np.linalg.norm(Z, axis=1)
    if (norm <= 0).any():
        raise ValueError("Empty feature")
    z = Z / norm[:, None]
    n, classes = base.shape
    rows = np.arange(n)
    delta = np.zeros((classes, z.shape[1]))
    present = np.zeros_like(base, dtype=bool)
    present[rows, y] = True
    labels = np.array([], dtype=np.int64)
    rivals = np.array([], dtype=np.int64)
    a = np.zeros(0)
    log = []
    for _ in range(32):
        current = base + Z @ delta.T
        gap = current[rows, y, None] - current
        gap[rows, y] = np.inf
        new, other = np.where((gap < margin) & ~present)
        if not len(new) and gap.min() >= margin * 0.95:
            break
        present[new, other] = True
        labels = np.r_[labels, new]
        rivals = np.r_[rivals, other]
        a = np.r_[a, np.zeros(len(new))]
        size = len(labels)
        indices = np.arange(size)
        B = csr_matrix(
            (
                np.r_[np.ones(size), -np.ones(size)],
                (np.r_[y[labels], rivals], np.r_[indices, indices]),
            ),
            shape=(classes, size),
        )
        A = z[labels]
        d = (margin - base[labels, y[labels]] + base[labels, rivals]) / norm[labels]

        def dual(coefs, incidence=B, features=A, rhs=d):
            w = incidence @ (features * coefs[:, None])
            grad = np.einsum("ij,ij->i", incidence.T @ w, features) - rhs
            return 0.5 * np.einsum("ij,ij->", w, w) - coefs @ rhs, grad

        result = minimize(
            dual,
            a,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None)] * size,
            options={"maxiter": 150, "gtol": 1e-9, "ftol": 1e-14, "maxcor": 12},
        )
        a = result.x
        delta = B @ (A * a[:, None])
        log.append(
            {"constraints": size, "new": len(new), "iterations": int(result.nit)}
        )
    else:
        raise RuntimeError("Could not certify all imposed margins")
    change = solve_triangular(L.T, delta.T, lower=False, check_finite=False).T
    if not np.isfinite(change).all():
        raise ValueError("Invalid constrained fit")
    return change, {
        "iterations": log,
        "minimum_margin": float(gap.min()),
        "rms": float(np.sqrt(np.mean(change**2))),
    }


@torch.no_grad()
def train_head(m, x, y, keep, cal, margin=MARGIN):
    h = constant(m.hidden(x[keep])).numpy()
    ref = constant(m.hidden(cal)).numpy()
    head = constant(m.b.weight).numpy().astype(np.float64)
    head[:, -1] = m.b.bias.numpy()
    upd, log = fit_margins(h, h @ head.T, y[keep].numpy(), ref, margin)
    final = torch.from_numpy(head + upd).float()
    m.b.weight.copy_(final[:, :-1])
    m.b.bias.copy_(final[:, -1])
    return log


@torch.no_grad()
def tally(before, candidate, post, y):
    good = before.argmax(1) == y
    won = candidate.argmax(1) == y
    now = post.argmax(1) == y
    return {
        "n": len(y),
        "start": int(good.sum()),
        "candidate": int(won.sum()),
        "after": int(now.sum()),
        "lost": int((good & ~won).sum()),
        "fixed": int((good & ~won & now).sum()),
        "wins": int((~good & won).sum()),
        "lost_wins": int((~good & won & ~now).sum()),
        "dropped_correct": int((won & ~now).sum()),
        "extra": int((~good & ~won & now).sum()),
        "losses": [
            float(torch.nn.functional.cross_entropy(z, y))
            for z in (before, candidate, post)
        ],
    }


def both(before, cand, post, y):
    return {
        k: tally(*items)
        for k, items in zip(
            ("old", "new"),
            zip(*(tensor.chunk(2) for tensor in (before, cand, post, y)), strict=True),
            strict=True,
        )
    }


def old_models(folder, seed):
    manifest = read(folder / f"history/{seed}/manifest.json")
    a = restore(folder, manifest["entries"][0])
    b = restore(
        folder, next(e for e in manifest["entries"] if e["step"] == manifest["chosen"])
    )
    return a, b


@torch.no_grad()
def repair(folder, d, seed):
    original, trained = old_models(folder, seed)
    observed = panels(d)
    left, right = (
        predict(original, observed[:, 1:-1]),
        predict(trained, observed[:, 1:-1]),
    )
    trace = read(folder / f"traces/{seed}.json")
    if {r["id"] for r in trace["cases"]} != set(
        ((left.argmax(1) == observed[:, -1]) & (right.argmax(1) != observed[:, -1]))
        .nonzero()
        .flatten()
        .tolist()
    ):
        raise ValueError("Unmatched trace")
    results = []
    for size in CONTEXTS:
        x, y = windows(folder, PAIR, size)
        if not torch.equal(observed[:, 1:-1], x[:, -16:]) or not torch.equal(
            observed[:, -1], y
        ):
            raise ValueError("Misaligned context")
        flags = reserve(x, y, left, right)
        conflicts = int(flags["conflicts"].sum())
        if size > 16 and conflicts and size != CONTEXTS[-1]:
            continue
        expanded = extend(trained, size)
        calibration, _ = windows(folder, PAIR, size, "calibration")
        diag = train_head(expanded, x, y, flags["required"], calibration)
        ckpt = freeze(folder, expanded, f"repair/{seed}/fit{size}")
        ckpt["context"] = size
        expanded = restore(folder, ckpt)
        batches = {}
        for batch in (1024, 31, 1):
            post = predict(expanded, x, batch)
            batches[str(batch)] = both(left, right, post, y)
            if not ((post.argmax(1) == y) | ~flags["required"]).all():
                raise ValueError("A protected target failed after export")
        results.append(
            {
                "checkpoint": ckpt,
                "fit": diag,
                "conflicts": conflicts,
                "batches": batches,
            }
        )
        print(
            seed,
            size,
            conflicts,
            "conflicts, repaired",
            sum(v["fixed"] for v in batches["1024"].values()),
            flush=True,
        )
        if not conflicts:
            break
    return {"seed": seed, "repairs": results}


def run(folder):
    d = corpus(folder, pair=PAIR)
    for seed in SEEDS:
        path = folder / f"repair/{seed}/results.json"
        if not path.exists():
            store(path, repair(folder, d, seed))


if __name__ == "__main__":
    run(setup(__doc__))
