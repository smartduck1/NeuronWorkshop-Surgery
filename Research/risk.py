"""Fit a pre-edit loss forecast without protected labels at prediction time. Compare simpler confidence alarms."""

import math

import numpy as np
import torch
from anticipate import capture, joined
from observations import parent_refs
from scipy.optimize import minimize
from scipy.special import logsumexp
from study import SEEDS, file_hash, predict, read, restore, setup, store


def witness(folder):
    ck = read(folder / "forecast/witness.json")["checkpoint"]
    return restore(folder, ck)


def features(p, x, aux):
    # Targets, individual IDs and fitted veto values are deliberately absent.
    old, r = p.left, p.rival
    ids = torch.arange(len(x))

    def summary(z):
        log = z.log_softmax(1)
        prob = log.exp()
        a, b = log[ids, old], log[ids, r]
        return (
            a,
            b,
            prob[ids, old],
            prob[ids, r],
            -(prob * log).sum(1),
            log.max(1).values,
        )

    def kind(a):
        return [
            v.float()
            for v in [
                a == 32,
                (a >= 65) & (a <= 90),
                (a >= 97) & (a <= 122),
                (a >= 48) & (a <= 57),
            ]
        ]

    z = predict(aux, x, 256)
    general = torch.stack(
        [
            *summary(p.b),
            *summary(p.z),
            p.gap,
            p.proposed,
            p.proposed - p.gap,
            *kind(x[:, -1]),
            *kind(old),
            *kind(r),
        ],
        1,
    )
    extra = torch.stack(summary(z), 1)
    return torch.cat((general, extra), 1).double().numpy(), general.size(1)


def fit(x, y):
    mean = np.mean(x, axis=0)
    sd = np.std(x, axis=0).clip(min=0.05)
    inputs = np.clip((x - mean) / sd, -5, 5)
    inputs = np.column_stack([np.ones(len(x)), inputs])
    targets = np.eye(3)[y]

    def objective(flat):
        w = flat.reshape(-1, 3)
        z = inputs @ w
        logp = z - logsumexp(z, axis=1, keepdims=True)
        grad = inputs.T @ (np.exp(logp) - targets)
        grad[1:] += 10.0 * w[1:]
        return -np.sum(targets * logp) + 5.0 * np.sum(w[1:] ** 2), grad.reshape(-1)

    sol = minimize(
        objective,
        np.zeros(inputs.shape[1] * 3),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if not sol.success:
        raise ValueError("Fit failed")
    return {
        "mu": mean.tolist(),
        "sd": sd.tolist(),
        "weights": sol.x.reshape(-1, 3).tolist(),
    }


def estimate(record, feat):
    w = np.asarray(record["weights"])
    f = feat[:, : len(w) - 1]
    x = np.clip((f - np.asarray(record["mu"])) / np.asarray(record["sd"]), -5.0, 5.0)
    z = w[0] + x @ w[1:]
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def advise(rules, feat):
    # Index 0 is neither side, 1 the original answer, 2 the proposed answer.
    a = estimate(rules["joint"], feat)
    lite = estimate(rules["small"], feat)
    return {
        "joint": a[:, 1],
        "small": lite[:, 1],
        "parent": feat[:, 2],
        "reader": -feat[:, 9],
        "second": feat[:, -4],
        "gain": a[:, 2],
    }


def grades(old, candidate, y):
    return np.where(old == y, 1, np.where(candidate == y, 2, 0))


def review(prob, y, settings):
    scores = {}
    harmful = y == 1
    benefit = y == 2
    n = len(y)
    n_alarm = math.ceil(0.05 * n)

    def vals(mask):
        return {
            "review": int(mask.sum()),
            "found": int((mask & harmful).sum()),
            "discarded": int((mask & benefit).sum()),
            "other": int((mask & (y == 0)).sum()),
        }

    for key, q in prob.items():
        if key == "gain":
            continue
        order = np.argsort(-q, kind="stable")
        flagged = np.zeros(n, dtype=bool)
        flagged[order[:n_alarm]] = True
        ranks = harmful[order]
        ap = float(
            ((np.cumsum(ranks) / np.arange(1, n + 1)) * ranks).sum()
            / max(1, ranks.sum())
        )
        scores[key] = {**vals(flagged), "ap": ap}
    ph = prob["joint"]
    scores["balanced"] = vals(ph > prob["gain"])
    scores["cautious"] = vals(ph * settings["cost"] > prob["gain"])
    return {
        "n": n,
        "wins": int(benefit.sum()),
        "losses": int(harmful.sum()),
        "scores": scores,
        "expected_losses": float(ph.sum()),
        "brier": float(((ph - harmful) ** 2).mean()) if n else None,
    }


def combine(arrays):
    return {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def run(folder):
    aux = witness(folder)
    feats = []
    labels = []
    for s in SEEDS:
        g = joined(folder, s, ["development", "early"])
        m = restore(folder, parent_refs(folder, s)[1])
        p = capture(m, g)
        f, cut = features(p, g["x"], aux)
        crossed = (
            p.b + torch.relu(torch.logit(p.z.softmax(1), eps=1e-6) - 1.5) * 2
        ).argmax(1) != p.left
        feats.append(f[crossed.numpy()])
        labels.append(
            grades(
                p.left[crossed].numpy(),
                p.rival[crossed].numpy(),
                g["y"][crossed].numpy(),
            )
        )
    feat = np.concatenate(feats)
    label = np.concatenate(labels)
    settings = {
        "cost": 10,
        "top_fraction": 0.05,
        "comparison": "ranking among proposed top-1 switches",
        "test": ["state_union", "webtext"],
        "primary": "joint",
        "post": "same threshold frozen before both tests",
        "output": "pre-edit veto switches",
        "split": ["development", "early"],
    }
    rules = {
        "joint": fit(feat, label),
        "small": fit(feat[:, :cut], label),
        "examples": np.bincount(label, minlength=3).tolist(),
        "settings": settings,
        "witness": read(folder / "forecast/witness.json")["checkpoint"],
    }
    manifest = folder / "forecast/risk.json"
    store(manifest, rules)
    print("Forecast fit", rules["examples"], flush=True)
    # Retrospective hindcast, separate from the two prospective corpora.
    alarms = []
    targets = []
    for s in SEEDS:
        g = joined(folder, s, ["late"])
        p = capture(restore(folder, parent_refs(folder, s)[1]), g)
        f, _ = features(p, g["x"], aux)
        changed = p.forecast() != p.left
        alarms.append(advise(rules, f[changed.numpy()]))
        targets.append(
            grades(
                p.left[changed].numpy(),
                p.rival[changed].numpy(),
                g["y"][changed].numpy(),
            )
        )
    report = review(combine(alarms), np.concatenate(targets), settings)
    print(report, flush=True)
    store(
        folder / "forecast/retrospective.json",
        {"lock": file_hash(manifest), "summary": report},
    )


if __name__ == "__main__":
    run(setup(__doc__))
