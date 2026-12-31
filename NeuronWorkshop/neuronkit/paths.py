"""Rank a potential writer-to-reader connection on paired activations. NumPy only."""

import numpy as np


def matrix(value, name):
    x = np.asarray(value)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "iuf":
        raise ValueError(f"{name} should be a nonempty, real 2D matrix")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return x


def checked_labels(y, n, c):
    y = np.asarray(y)
    if (
        y.shape != (n,)
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() >= c
        or np.unique(y).size != c
    ):
        raise ValueError(
            "Use consecutive integer labels starting at 0 with every class represented"
        )
    return y


def find_routes(task, labels, protected, alignment=None, *, top=5, risk=1.0, excluded=()):
    """Rows are observations. Columns are candidate neurons. One versus rest for each label.
    Alignment is optional signed cosine of each reader direction with each class direction.
    """
    a = matrix(task, "task")
    p = matrix(protected, "protected")
    if p.shape[1] != a.shape[1]:
        raise ValueError("mismatched neuron counts")
    c = len(np.unique(labels))
    if c < 2 or not isinstance(top, int) or top <= 0 or not np.isfinite(risk) or risk < 0:
        raise ValueError("bad class count, risk or top")
    y = checked_labels(labels, len(a), c)
    if min(np.bincount(y)) < 2:
        raise ValueError("need at least two cases per class")
    if alignment is not None:
        alignment = matrix(alignment, "alignment")
        if alignment.shape != (a.shape[1], c) or np.max(abs(alignment)) > 1.0001:
            raise ValueError("expected signed neuron-by-class cosine matrix")
    keep = np.ones(a.shape[1], bool)
    for i in excluded:
        if not isinstance(i, (int, np.integer)) or i < 0 or i >= len(keep):
            raise ValueError("bad exclusion")
        keep[i] = False
    if not keep.any():
        raise ValueError("excluded every candidate")
    # Center with the task mean. Do not center guards, since persistent firing is a risk too.
    center = a - a.mean(0)
    sd = np.sqrt(np.mean(center**2, axis=0))
    active = sd > 1e-10
    guard = np.sqrt(np.mean(p * p, axis=0))
    output = []
    for k in range(c):
        pick = y == k
        pos = a[pick]
        frac = pick.mean()
        corr = center[pick].mean(0) * np.sqrt(frac / (1.0 - frac)) / np.maximum(sd, 1e-10)
        leak = guard / np.maximum(np.sqrt(np.mean(pos * pos, axis=0)), 1e-10)
        orientation = np.sign(corr)
        read = np.ones_like(corr) if alignment is None else orientation * alignment[:, k]
        utility = abs(corr) * np.maximum(0.0, read) / (1 + risk * leak)
        valid = keep & active & np.isfinite(utility) & (utility > 0)
        indices = np.flatnonzero(valid)
        ranked = indices[np.argsort(-utility[indices], kind="stable")[:top]]
        output.append(
            [
                dict(
                    index=int(j),
                    score=float(utility[j]),
                    correlation=float(corr[j]),
                    protected_ratio=float(leak[j]),
                    direction=int(orientation[j]),
                    cosine=None if alignment is None else float(alignment[j, k]),
                )
                for j in ranked
            ]
        )
    return output


def gate_library(train, labels, protected, gate, *, ridge=0.20):
    """A pre-existing gate plus ridge-fitted contrast directions. Returns [candidate, class, input]."""
    x = matrix(train, "train")
    p = matrix(protected, "protected")
    g = matrix(gate, "gate")
    if (
        not np.isfinite(ridge)
        or ridge <= 0
        or x.shape[1] != p.shape[1]
        or x.shape[1] != g.shape[1]
        or len(g) < 2
    ):
        raise ValueError("gate geometry or ridge")
    y = checked_labels(labels, len(x), len(g))
    target = np.eye(len(g))[y]
    target -= target.mean(0)
    if len(x) + len(p) < x.shape[1]:
        a = np.concatenate((x, np.sqrt(len(x) / len(p)) * p))
        h = a @ a.T
        h.flat[:: len(h) + 1] += ridge
        b = np.zeros((len(a), len(g)))
        b[: len(x)] = target
        dirs = (a.T @ np.linalg.solve(h, b)).T
    else:
        h = x.T @ x + (len(x) / len(p)) * (p.T @ p)
        h.flat[:: len(h) + 1] += ridge
        dirs = np.linalg.solve(h, x.T @ target).T
    if not np.isfinite(dirs).all():
        raise ValueError("non-finite solution")
    amount = np.median(np.abs(x @ g.T))
    if amount < 1e-7:
        raise ValueError("reference gate has no drive")
    options = [
        (1.0, 0.0),
        (0.75, 0.5),
        (1.0, 0.5),
        (0.75, 1.0),
        (1.0, 1.0),
        (0.5, 1.5),
        (0.75, 1.5),
        (1.0, 2.0),
        (0.5, 2.0),
        (0.25, 2.0),
    ]
    z = np.empty((len(options), *g.shape), dtype=g.dtype)
    for i, (a, b) in enumerate(options):
        np.multiply(g, a, out=z[i])
        if b:
            z[i] += b * amount * dirs
    if not np.isfinite(z).all():
        raise ValueError("gate library overflow")
    return z, options


def rank_gates(bank, task, labels, protected, up, *, risk=2.0):
    """Rank candidate matrices by paired validation. Local drive is a proxy, never a pass/fail result."""
    x = matrix(task, "task")
    t = matrix(protected, "protected")
    u = matrix(up, "up")
    gs = np.asarray(bank, dtype=np.float64)
    if (
        gs.ndim != 3
        or not len(gs)
        or not np.isfinite(gs).all()
        or gs.shape[2] != x.shape[1]
        or t.shape[1] != x.shape[1]
        or u.shape != (len(x), gs.shape[1])
        or not np.isfinite(risk)
        or risk < 0
    ):
        raise ValueError("shape or value mismatch")
    y = checked_labels(labels, len(x), gs.shape[1])

    def silu(a):
        return a / (1 + np.exp(-np.clip(a, -60, 60)))

    rows = []
    for j, g in enumerate(gs):
        taskgate = x @ g.T
        m = silu(taskgate) * u
        guard = t @ g.T
        ok = (m.argmax(1) == y) & (taskgate[np.arange(len(x)), y] > 0)
        wrong = m.copy()
        wrong[np.arange(len(x)), y] = -np.inf
        true = m[np.arange(len(x)), y]
        margin = (true - wrong.max(1)) / (np.abs(true) + np.max(np.abs(m), 1) + 1e-9)
        spill = float((guard.max(1) > 0).mean())
        near = float((guard.max(1) > -10).mean())
        score = float(
            ok.mean() + 0.05 * np.clip(margin, -1, 1).mean() - risk * (spill + 0.05 * near)
        )
        rows.append(
            dict(
                index=j,
                score=score,
                hits=int(ok.sum()),
                count=len(ok),
                spill=spill,
                near=near,
            )
        )
    return sorted(rows, key=lambda r: (-r["score"], r["index"]))
