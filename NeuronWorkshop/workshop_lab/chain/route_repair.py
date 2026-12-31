"""Recover classification and page-vote gains by adjusting a shared final matrix.

Supply arrays a and b (reference and donor logits), y (labels), f (features),
w and u (old and new weights), ratio (row geometry). Parent and donor must
use the same features and bias. Use mapping='scripts' for the original column
layout. Every candidate is tested again at its actual stored precision.
"""

from __future__ import annotations
import numpy as np
from workshop_core.common import require as check, as_int, number, name_ok
from .page_trace import policy, pooled, layouts, flatten, route


def surfaces(logits, ratio, **settings):
    """Evaluate vote thresholds and pairwise margins for an arbitrary class mapping."""
    logits, ratio = np.asarray(logits), np.asarray(ratio)
    check(
        logits.ndim == 3
        and ratio.shape == logits.shape[:2]
        and np.isfinite(ratio).all(),
        "Use a batch of pages and matched geometry",
    )
    _, s, n = pooled(logits, **settings)
    _, width, rare, _ = policy(logits.shape[-1], **settings)
    score = s.max(-1)
    bins = s.argmax(-1)[:, :, None] == np.arange(width)
    weight = (ratio >= 2.5) & (score >= 0.6) & (score > n)
    votes = (bins * (weight * score * np.minimum(12, ratio))[:, :, None]).sum(1)
    left, right = np.triu_indices(width, 1)
    n = n[..., None]
    parts = [s - 0.97, s - 0.8, s - 0.6, s - 0.2, s - 0.98 * n, s - n, n - 0.5]
    if rare is not None:
        parts.append(s[:, :, rare] - 0.985)
    parts.extend([s[:, :, left] - s[:, :, right], votes[:, left] - votes[:, right]])
    return np.concatenate([v.reshape(len(s), -1) for v in parts], axis=1)


def boundary(
    now, ref, rat, k, want, features, *, samples=32, return_offset=False, **settings
):
    """Bracket an actual switch near a known good endpoint, then find a local supporting plane.

    The sampled line can contain other crossings. The returned plane is only
    a proposal. solve rechecks every original decision after each update.
    """
    now, ref, rat, features = [np.asarray(v, float) for v in (now, ref, rat, features)]
    check(
        now.ndim == 2
        and now.shape == ref.shape
        and features.ndim == 2
        and len(features) == len(now)
        and rat.shape == (len(now),)
        and 0 <= k < len(now),
        "Unaligned page",
    )

    def one(t):
        return int(route((now + t * (ref - now))[None], rat[None], **settings)[0, k])

    check(one(0) != want and one(1) == want, "No verified crossing")
    # Prefer a sufficient single-row intervention. Moving the whole reference
    # page can otherwise "repair" this vote by damaging a different row.
    if return_offset and len(now) > 1:
        for j in [k] + [i for i in range(len(now)) if i != k]:
            candidate = now.copy()
            candidate[j] = ref[j]
            if int(route(candidate[None], rat[None], **settings)[0, k]) == want:
                ref = candidate
                break
    n = as_int(samples, "samples", 2, 2048)
    hi = 1.0
    for step in range(n - 1, -1, -1):
        lo = step / n
        if one(lo) != want:
            break
        hi = lo
    for _ in range(28):
        t = (hi + lo) / 2
        if one(t) == want:
            hi = t
        else:
            lo = t
    pivot = now + (ref - now) * ((hi + lo) * 0.5)

    def sf(v):
        return surfaces(v, np.broadcast_to(rat, v.shape[:2]), **settings)

    val = sf(pivot[None])[0]
    direction = (ref - now).ravel()
    h = 1.0e-6
    # Keep only signals near a threshold and differentiate in chunks.
    spots = np.flatnonzero(np.abs(val) < 1.0e-5)
    check(len(spots) > 0, "No nearby decision surface")
    slope = np.zeros(len(spots))
    norms = np.zeros(len(spots))
    block = max(1, min(32, (1 << 18) // max(now.size, len(val))))

    def pieces():
        for start in range(0, now.size, block):
            ix = np.arange(start, min(start + block, now.size))
            basis = np.zeros((len(ix), now.size))
            basis[np.arange(len(ix)), ix] = h
            basis = basis.reshape(-1, *now.shape)
            yield (
                ix,
                (sf(pivot + basis)[:, spots] - sf(pivot - basis)[:, spots]) / (2 * h),
            )

    for ix, g in pieces():
        slope += direction[ix] @ g
        norms += (g * g).sum(0)
    choices = np.flatnonzero((np.abs(slope) > 1.0e-10) & (norms < 25))
    check(len(choices) > 0, "Unidentified decision surface")
    j = choices[np.argmin(np.abs(val[spots[choices]] / slope[choices]))]
    normal = np.concatenate([grad[:, j] for ix, grad in pieces()]).reshape(
        now.shape
    ) * np.sign(slope[j])
    clearance = float(np.sum((ref - pivot) * normal))
    margin = min(0.00012, 0.35 * max(0.0, clearance))
    if return_offset:
        return normal.T @ features, margin, float(np.sum((pivot - now) * normal))
    return normal.T @ features, margin, float(hi)


def project(A, B):
    """Find a small feasible move for local half-space constraints, or abstain."""
    a, b = np.asarray(A, float), np.asarray(B, float)
    check(
        a.ndim == 2
        and a.size
        and b.shape == (len(a),)
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Use constraint rows and a threshold per row",
    )
    length = (a * a).sum(1)
    check(np.all(length > 0), "Zero normal")
    try:
        from scipy.optimize import minimize
    except ImportError:
        minimize = None
    if minimize is not None and len(a) <= 4096:

        def cost(x):
            y = x @ a
            return 0.5 * y @ y - x @ b, a @ y - b

        p = minimize(
            cost,
            np.zeros(len(a)),
            jac=True,
            bounds=[(0, None)] * len(a),
            method="L-BFGS-B",
            options={"ftol": 1.0e-15, "gtol": 1.0e-11, "maxiter": 3000},
        )
        v = p.x @ a
    else:
        # Dual coordinate projection also runs in a NumPy-only installation.
        x = np.zeros(len(a))
        v = np.zeros(a.shape[1])
        for _ in range(3000):
            largest = 0.0
            for i, row in enumerate(a):
                delta = max(-x[i], (b[i] - row @ v) / length[i])
                x[i] += delta
                v += delta * row
                largest = max(largest, abs(delta))
            if largest < 1.0e-10:
                break
    check(
        np.isfinite(v).all() and (b - a @ v).max() < 1.0e-5,
        "Inconsistent boundaries, abstaining",
    )
    return v


def _inputs(d):
    y = np.asarray(d["y"])
    a, b, f, w, u, r = [
        np.asarray(d[k], float) for k in ("a", "b", "f", "w", "u", "ratio")
    ]
    check(
        a.ndim == f.ndim == w.ndim == 2
        and a.shape == b.shape
        and f.shape[0] == len(a) > 0
        and u.shape == w.shape == (a.shape[1], f.shape[1])
        and f.shape[1] > 0
        and r.shape == y.shape == (len(a),)
        and y.dtype.kind in "iu"
        and np.all((y >= 0) & (y < a.shape[1]))
        and (r >= 0).all()
        and all(np.isfinite(m).all() for m in (a, b, f, w, u, r)),
        "Invalid final-layer data",
    )
    check(
        np.allclose(a + f @ (u - w).T, b, rtol=2.0e-5, atol=1.0e-5),
        "Donor logits do not come from the stated weight change",
    )
    return a, b, y, f, w, u, r


def _layouts(y, pages, size, seed):
    if pages is None:
        return layouts(y, seed, size=size)
    check(type(pages) is dict and pages, "Supply a named table of row indices")
    result = {}
    for key, indices in pages.items():
        name_ok(key)
        ix = np.asarray(indices)
        check(
            key not in ("raw", "cuts", "step")
            and ix.ndim == 2
            and ix.dtype.kind in "iu"
            and np.array_equal(np.sort(ix.ravel()), np.arange(len(y))),
            "Page indices must cover each row once",
        )
        result[key] = ix
    return result


def _whiten(cov):
    check(np.isfinite(cov).all() and cov.trace() > 0, "No editable features")
    return np.linalg.inv(
        np.linalg.cholesky(cov + 0.1 * cov.trace() / len(cov) * np.eye(len(cov)))
    )


def solve(
    d,
    scale=1.0,
    steps=12,
    *,
    pages=None,
    size=8,
    seed=195502,
    storage="float32",
    verbose=False,
    **settings,
):
    """Return a stored proposal only when no required raw or grouped decisions are lost."""
    a, b, y, f, w, u, r = _inputs(d)
    store = np.dtype(storage)
    check(
        store.kind == "f" and store.itemsize in (2, 4, 8),
        "Use a floating storage dtype",
    )
    base = w + (u - w) * number(scale)
    target = policy(a.shape[1], **settings)[0][y]
    duties = []
    for name, ix in _layouts(y, pages, size, seed).items():
        old, new = (flatten(ix, x, r, **settings) for x in (a, b))
        gain = (target == new) & (old != target)
        duties.append((name, ix, np.where(gain, new, old), gain))
    raw0, raw1 = a.argmax(1), b.argmax(1)
    good = (raw0 == y) | (raw1 == y)
    cur = base.copy()
    inv = _whiten(f.T @ f / len(y))
    cuts, bounds, history = [], [], []
    for j in range(as_int(steps, "steps", 1, 1000) + 1):
        cur = cur.astype(store).astype(float)
        z = a + f @ (cur - w).T
        check(np.isfinite(z).all(), "Unrepresentable final matrix")
        pred = z.argmax(1)
        bad = np.flatnonzero(good & (pred != y))

        def put(normal, margin):
            g = (normal @ inv.T).ravel()
            n = np.linalg.norm(g)
            check(n > 0 and np.isfinite(n), "Uneditable condition")
            cuts.append(g / n)
            bounds.append((margin + np.sum((cur - base) * normal)) / n)

        for i in bad:
            pos, neg = y[i], pred[i]
            normal = np.zeros_like(cur)
            normal[pos], normal[neg] = f[i], -f[i]
            ref = b if pos == raw1[i] else a
            put(
                normal,
                z[i, neg]
                - z[i, pos]
                + max(1.0e-6, min(0.001, 0.25 * (ref[i, pos] - ref[i, neg]))),
            )
        stats = dict(raw=len(bad))
        for name, ix, goal, gain in duties:
            changed = np.argwhere(route(z[ix], r[ix], **settings) != goal[ix])
            stats[name] = len(changed)
            for page, slot in changed:
                idx = ix[page]
                i = idx[slot]
                ref = b if gain[i] else a
                normal, margin, pivot = boundary(
                    z[idx],
                    ref[idx],
                    r[idx],
                    slot,
                    goal[i],
                    f[idx],
                    return_offset=True,
                    **settings,
                )
                put(normal, pivot + margin)
        violations = sum(stats.values())
        stats.update(step=j, cuts=len(cuts))
        history.append(stats)
        if verbose:
            print("Iteration", j, stats)
        if not violations:
            return cur.astype(store), history
        if j == steps:
            break
        cur = base + project(cuts, bounds).reshape(w.shape) @ inv
    raise ValueError(
        "No stored solution passed the original and donor checks within the step budget"
    )


__all__ = ["surfaces", "boundary", "project", "solve"]
