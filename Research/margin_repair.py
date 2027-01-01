"""Solve multiclass margin constraints inside the existing final FFN output projection."""

import numpy as np
import torch
from deep_data import arguments
from deep_fit import EDIT, restore_delta, save
from scipy.linalg import solve
from scipy.optimize import minimize
from study import file_hash, read, store
from verdict import check


def protect(features, labels, margin=0.06, ridge=0.4):
    """Find a rank <= classes-1 additive update. Needs an RMS normalization followed by a bias-free output head."""
    x, y, head, scale = [
        features[k].double().numpy() for k in ("x", "y", "head", "scale")
    ]
    target = np.asarray(labels)
    n, _width = x.shape
    classes = len(head)
    check(
        0 < margin
        and 0 < ridge
        and classes >= 2
        and target.shape == (n,)
        and target.dtype.kind in "iu"
        and (target >= 0).all()
        and (target < classes).all(),
        "Bad labels, margin or penalty",
    )
    check(
        y.shape == (n, head.shape[1])
        and scale.shape == (n,)
        and (scale > 0).all()
        and all(np.isfinite(v).all() for v in (x, y, head, scale)),
        "Bad activations",
    )
    check(np.linalg.matrix_rank(head) == classes, "Rank-deficient output head")
    # Normalization divides every candidate score in the row by the same positive number.
    z = (y @ head.T) * scale[:, None]
    A = x * scale[:, None]
    ids = np.arange(n)
    rivals = np.array([[j for j in range(classes) if j != t] for t in target])
    score = z[ids, target, None] - z[ids[:, None], rivals]
    rhs = margin - score
    # Penalize both the weight move and collateral changes on protected inputs.
    K = A @ A.T
    lam = ridge * np.trace(K) / n
    W = solve(K + lam * np.eye(n), A, assume_a="pos")
    J = A @ W.T

    def dual(alpha):
        a = alpha.reshape(n, classes - 1)
        v = np.zeros((n, classes))
        v[ids[:, None], rivals] = -a
        v[ids, target] = a.sum(1)
        return v

    def objective(alpha):
        v = dual(alpha)
        r = J @ v
        m = r[ids, target, None] - r[ids[:, None], rivals]
        return 0.5 * np.sum(v * r) - alpha @ rhs.ravel(), (m - rhs).ravel()

    result = minimize(
        objective,
        np.zeros(rhs.size),
        method="L-BFGS-B",
        bounds=[(0, None)] * rhs.size,
        jac=True,
        options={"maxiter": 1200, "ftol": 1e-13, "gtol": 1e-7, "maxcor": 15},
    )
    direction = W.T @ dual(result.x)
    delta = np.linalg.pinv(head) @ direction.T
    final = z + A @ direction
    gap = (final[ids, target, None] - final[ids[:, None], rivals]).min()
    check(
        np.isfinite(delta).all() and gap >= margin * 0.97,
        "Infeasible guard set or unconverged margin repair",
    )
    return torch.tensor(delta, dtype=torch.float32), {
        "required": n,
        "initial_failures": int((score.min(1) <= 0).sum()),
        "margin": margin,
        "ridge": ridge,
        "min_surrogate_gap": float(gap),
        "steps": int(result.nit),
        "solver": str(result.message),
        "rank_before_rounding": int(np.linalg.matrix_rank(direction)),
        "norm": float(np.linalg.norm(delta)),
    }


def coverage(votes, truth):
    v = np.asarray(list(votes.values()))
    t = np.asarray(truth)
    check(len(t) > 0 and v.shape == (len(votes), len(t)), "Wrong target set")
    return (v == t).any(axis=0)


def run(a):
    p = a.folder / "transform"
    forecast = read(p / "search-forecast.json")
    actual = read(p / "search-scored.json")
    y = np.array(actual["truth"])
    v = forecast["votes"]
    selected = coverage(v, y)
    before = read(p / "features-search.json")
    data = restore_delta(a.folder, before["record"])
    check(data["z"].argmax(1).tolist() == v["mix17"], "Wrong checkpoint")
    h = {k: (z if k == "head" else z[selected]) for k, z in data.items()}
    delta, log = protect(h, y[selected])
    lock = save(a.folder, "protected", {EDIT[-1]: delta})
    store(
        p / "guard-policy.json",
        {
            "checkpoint": "mix17",
            "scores": file_hash(p / "search-scored.json"),
            "search": file_hash(p / "search-forecast.json"),
            "protected": np.where(selected)[0].tolist(),
            "weights": lock,
            "solver": log,
            "full_runs": ["search", "replication", "blind", "reserve", "future"],
        },
    )
    print(log, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
