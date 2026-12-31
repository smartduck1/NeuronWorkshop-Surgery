"""Test page- and row-level voting on script or class predictions."""

from __future__ import annotations
import numpy as np
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import read
from workshop_lab.vision.vision_inputs import digest
from workshop_lab.vision.readercheck import TARGET
from workshop_lab.vision.readercheck import NAMES


def layouts(y, seed=195502, *, size=8):
    check(
        type(size) is int and size > 0 and len(y) > 0 and len(y) % size == 0,
        "Use equal groups or provide explicit page indices",
    )
    idx = np.arange(len(y))
    group = np.empty_like(idx)
    group[np.argsort(y, kind="stable")] = idx // size
    mixed = idx.copy()
    np.random.default_rng(seed).shuffle(mixed)
    return {
        k: np.argsort(g, kind="stable").reshape(-1, n)
        for k, g, n in [
            ("solo", idx, 1),
            ("ordered", group, size),
            ("mixed", mixed // size, size),
        ]
    }


def policy(n, *, mapping=None, rare=None, fallback=0):
    """Default to one output per class. Choose mapping='scripts' for the historical seven-column preset."""
    if type(mapping) is str:
        check(
            mapping == "scripts" and n == len(TARGET), "Unknown mapping preset or width"
        )
        mapping = TARGET
        if rare is None:
            rare = 4
    mapping = np.asarray(np.arange(n) if mapping is None else mapping)
    check(
        n >= 2 and mapping.shape == (n,) and mapping.dtype.kind in "iu",
        "Invalid page mapping",
    )
    readers = int(mapping.max()) + 1
    check(
        1 <= readers <= n
        and type(fallback) is int
        and 0 <= fallback < readers
        and set(mapping) - {-2} == set(range(readers))
        and (rare is None or type(rare) is int and 0 <= rare < readers),
        "Require consecutive reader IDs and optional neutral -2",
    )
    return mapping, readers, rare, fallback


def pooled(z, *, mapping=None, rare=None, fallback=0):
    """Return raw and merged probabilities along the final axis without rounding during differentiation."""
    z = np.asarray(z)
    check(
        z.ndim >= 1 and z.size > 0 and z.dtype.kind in "fiu" and np.isfinite(z).all(),
        "Invalid logits",
    )
    m, n, _, _ = policy(z.shape[-1], mapping=mapping, rare=rare, fallback=fallback)
    x = z.astype(float)
    p = np.exp(x - x.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    s = np.stack([p[..., m == i].sum(-1) for i in range(n)], -1)
    neutral = p[..., m == -2].sum(-1)
    return p, s, neutral


def route(z, r, detail=False, *, mapping=None, rare=None, fallback=0):
    """Apply the page vote and abstention rules. Alternative mappings may include neutral columns (-2)."""
    z, r = np.asarray(z), np.asarray(r)
    check(
        z.ndim == 3
        and r.shape == z.shape[:2]
        and np.isfinite(r).all()
        and np.all(r >= 0),
        "Invalid page or geometry",
    )
    mapping, readers, rare, fallback = policy(
        z.shape[-1], mapping=mapping, rare=rare, fallback=fallback
    )
    z = z.astype("f").astype(float)
    p, s, neutral = pooled(z, mapping=mapping)
    best = s.argmax(2)
    score = s.max(2)
    voter = (r >= 2.5) & (score >= 0.6) & (score > neutral)
    bins = best[:, :, None] == np.arange(readers)
    votes = (bins * (voter * score * np.minimum(12, r))[:, :, None]).sum(1)
    own = bins & (voter & (score >= 0.8))[:, :, None]
    hits = own.sum(1, keepdims=True)
    main = votes.argmax(1)[:, None]
    eligible = (hits > own) | (main[:, :, None] == np.arange(readers))
    likely = np.where(eligible, s, -1).argmax(2)
    high = np.take_along_axis(s, likely[:, :, None], 2)[:, :, 0]
    rule = np.select(
        [
            neutral >= 0.5,
            (score >= 0.97) & (r >= 2.5),
            (high >= 0.2) & (high > 0.98 * neutral),
        ],
        [0, 1, 2],
        3,
    )
    out = np.choose(rule, [main, best, likely, main])
    veto = (
        np.zeros_like(out, dtype=bool)
        if rare is None
        else (out == rare)
        & (hits[:, :, rare] < 2)
        & ~((s[:, :, rare] > 0.985) & (r >= 3.5))
    )
    out[veto] = fallback
    missing = votes.max(1) == 0
    if z.shape[1] == 1:
        missing |= score[:, 0] < 0.97
    out[missing] = -1
    if detail:
        return (
            out,
            dict(
                main=main[:, 0],
                votes=votes,
                hits=hits[:, 0],
                rule=rule,
                high=high,
                best=best,
                score=score,
                neutral=neutral,
                veto=veto,
                voter=voter,
                likely=likely,
                s=s,
            ),
        )
    return out


def flatten(pages, z, r, **policy):
    check(
        np.array_equal(np.sort(np.asarray(pages).ravel()), np.arange(len(z))),
        "Provide each row exactly once",
    )
    out = np.full(len(z), -99, int)
    out[pages] = route(z[pages], r[pages], **policy)
    check((out >= -1).all(), "missing pages")
    return out


def minimal(values):
    keep = []
    for m in sorted((int(x) for x in np.flatnonzero(values)), key=int.bit_count):
        if not any((m & k == k for k in keep)):
            keep.append(m)
    return keep


def label(i, names=NAMES):
    return names[i] if i >= 0 else "fallback" if i == -1 else "unscored"


def cache(folder, name):
    from workshop_core.common import inside
    from pathlib import Path

    folder = Path(folder)
    p = inside(folder, name + ".npz")
    check(
        digest(p) == read(inside(folder, "manifest.json"))["files"][name]["cache"],
        "bad cache",
    )
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


__all__ = [
    "policy",
    "pooled",
    "route",
    "flatten",
    "minimal",
    "label",
    "layouts",
    "cache",
]
