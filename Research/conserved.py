"""Learn one answer distribution, then read gain and loss probabilities for every proposed edit."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def combine(scores, names):
    a = np.stack([np.asarray(scores[k], dtype=np.float64) for k in names], 2)
    if a.ndim != 3 or a.shape[1] < 2 or not np.isfinite(a).all():
        raise ValueError("Expected matching finite class scores")
    return a - a.mean(1, keepdims=True)


def train_evidence(scores, names, answers):
    a = combine(scores, names)
    n, classes, width = a.shape
    if (
        answers.shape != (n,)
        or (answers < 0).any()
        or (answers >= classes).any()
        or answers.dtype.kind not in "iu"
    ):
        raise ValueError("One prior answer per example required")
    scales = a.std((0, 1)).clip(min=1.0e-5)
    a /= scales
    y = np.eye(classes)[answers]

    def objective(theta):
        z = a @ theta
        logp = z - logsumexp(z, axis=1, keepdims=True)
        grad = np.einsum("ijk,ij->k", a, np.exp(logp) - y)
        return -(logp * y).sum() + 0.5 * (theta @ theta), grad + theta

    sol = minimize(
        objective,
        np.full(width, 1 / width),
        method="L-BFGS-B",
        bounds=[(0, None)] * width,
        jac=True,
    )
    if not sol.success:
        raise ValueError("Calibration did not converge")
    return {
        "names": list(names),
        "weights": (sol.x / scales).tolist(),
        "classes": classes,
    }


def distribution(scores, model):
    x = combine(scores, model["names"])
    if x.shape[1] != model["classes"]:
        raise ValueError("Class count changed")
    return softmax(x @ np.asarray(model["weights"]), axis=1)


def assess(prob, old, new):
    if (
        prob.ndim != 2
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or not np.allclose(prob.sum(1), 1, rtol=1e-8, atol=1e-8)
    ):
        raise ValueError("Expected normalized probabilities")
    for choice in (old, new):
        if (
            choice.shape != (len(prob),)
            or choice.dtype.kind not in "iu"
            or (choice < 0).any()
            or (choice >= prob.shape[1]).any()
        ):
            raise ValueError("Invalid choices")
    ix = np.flatnonzero(old != new)
    gain = prob[ix, new[ix]]
    loss = prob[ix, old[ix]]
    return ix, np.column_stack(((1 - loss - gain).clip(0, 1), loss, gain))


def rank_edits(prob, old, options):
    """Expected net improvement. Compare to an explicit no-change option."""
    values = {}
    for name, new in options.items():
        _, p = assess(prob, old, new)
        values[name] = float((p[:, 2] - p[:, 1]).sum())
    return values
