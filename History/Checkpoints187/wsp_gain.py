"""Compute when fixed-feature weight edits improve, preserve or lose labeled answers."""

import argparse
from pathlib import Path

import numpy as np

from wsp_history import write


def intervals(base, target, y):
    a = np.asarray(base, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    y = np.asarray(y)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or y.shape != (len(a),)
        or a.shape[1] < 2
        or len(a) == 0
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.max() >= a.shape[1]
    ):
        raise ValueError("Incompatible logits or labels")
    idx = np.arange(len(a))
    gap = a[idx, y, None] - a
    slope = (b[idx, y, None] - b) - gap
    # np.argmax returns the first maximum. Be strict against earlier classes.
    strict = np.arange(a.shape[1])[None, :] < y[:, None]
    impossible = np.any((slope == 0) & ((gap < 0) | ((gap == 0) & strict)), axis=1)
    edge = np.divide(-gap, slope, out=np.zeros_like(gap), where=slope != 0)
    low = np.where(slope > 0, np.where(strict, np.nextafter(edge, np.inf), edge), -np.inf).max(1)
    high = np.where(slope < 0, np.where(strict, np.nextafter(edge, -np.inf), edge), np.inf).min(1)
    low[impossible] = np.inf
    high[impossible] = -np.inf
    return low, high


def sweep(base, target, y, grid, mask=None):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or (np.diff(grid) <= 0).any():
        raise ValueError("Require increasing finite gains")
    lo, hi = intervals(base, target, y)
    original = np.asarray(base).argmax(1) == y
    if mask is None:
        mask = np.ones(len(original), dtype=bool)
    if np.asarray(mask).dtype.kind != "b" or np.asarray(mask).shape != original.shape:
        raise ValueError("Bad mask")
    starts = np.searchsorted(grid, lo, side="left")
    ends = np.searchsorted(grid, hi, side="right")

    def counts(valid):
        changes = np.zeros(len(grid) + 1, dtype=np.int64)
        eligible = valid & (starts < ends)
        np.add.at(changes, starts[eligible], 1)
        np.add.at(changes, ends[eligible], -1)
        return changes.cumsum()[:-1]

    fixed = counts(mask & ~original)
    lost = (mask & original).sum() - counts(mask & original)
    return fixed, lost


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", type=Path, help="NPZ arrays base[N,C], targets[K,N,C], labels[N], optional ids[N]"
    )
    p.add_argument("out", type=Path)
    p.add_argument("--points", default=201, type=int)
    p.add_argument("--max-gain", default=1.0, type=float)
    p.add_argument("--loss-cost", default=1.0, type=float)
    args = p.parse_args()
    if (
        not 2 <= args.points <= 100001
        or not 0 < args.loss_cost < float("inf")
        or not 0 < args.max_gain < float("inf")
    ):
        p.error("Invalid search size or loss cost")
    with np.load(args.input, allow_pickle=False) as x:
        a = x["base"].astype(float)
        b = x["targets"].astype(float)
        y = x["labels"]
        if y.ndim != 1 or ("ids" in x and x["ids"].shape != y.shape):
            raise ValueError("Expected one ID per case")
        ids = list(map(str, x["ids"])) if "ids" in x else list(map(str, range(len(y))))
        if any(not s.strip() for s in ids):
            raise ValueError("Empty case ID")
    if len(ids) != len(y) or len(set(ids)) != len(ids) or b.ndim != 3 or not len(b):
        raise ValueError("Invalid case or edit list")
    grid = np.linspace(0, args.max_gain, args.points)
    table = []
    for j, t in enumerate(b):
        plus, minus = sweep(a, t, y, grid)
        score = plus - args.loss_cost * minus
        k = int(np.argmax(score))
        g = grid[k]
        before = a.argmax(1) == y
        after = (a + g * (t - a)).argmax(1) == y
        fixed = [ids[i] for i in np.flatnonzero(after & ~before)]
        lost = [ids[i] for i in np.flatnonzero(~after & before)]
        fallback = len(fixed) != int(plus[k]) or len(lost) != int(minus[k])
        if fallback:
            # Float rounding at a decision boundary can invalidate the closed-form optimum.
            # Directly score the entire grid if the chosen point fails its check.
            for i, gain in enumerate(grid):
                actual = (a + gain * (t - a)).argmax(1) == y
                plus[i] = np.count_nonzero(actual & ~before)
                minus[i] = np.count_nonzero(~actual & before)
            k = int(np.argmax(plus - args.loss_cost * minus))
            g = grid[k]
            after = (a + g * (t - a)).argmax(1) == y
            fixed = [ids[i] for i in np.flatnonzero(after & ~before)]
            lost = [ids[i] for i in np.flatnonzero(~after & before)]
        table.append(
            dict(
                edit=j,
                direct_fallback=fallback,
                gain=float(g),
                fixed=fixed,
                lost=lost,
                net=len(fixed) - len(lost),
                value=float(len(fixed) - args.loss_cost * len(lost)),
                tie_check=(len(fixed) == int(plus[k]) and len(lost) == int(minus[k])),
                curve=dict(fixed=plus.tolist(), lost=minus.tolist()),
            )
        )
    write(
        args.out,
        dict(gains=grid.tolist(), ranked=sorted(table, key=lambda v: v["value"], reverse=True)),
    )
    print("Evaluated", len(grid) * len(b), "settings. Use new cases for confirmation.")


if __name__ == "__main__":
    main()
