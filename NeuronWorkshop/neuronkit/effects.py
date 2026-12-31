"""Paired changes with cluster-aware uncertainty and explanations of repeats.

Use distinct scene IDs, not separate rows for repeated observations.
Equal-sized clusters allow a finite integer convolution of the empirical
distribution. See arXiv 2107.08019 for discrete bootstrap methods. Numeric
percentiles are a description of resampling these data. They do not give
exact population coverage. Very few clusters warrant special caution.
"""

from __future__ import annotations
from collections import Counter
from fractions import Fraction
import math
import numpy as np


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _array(a, name):
    v = np.asarray(a)
    _need(
        v.ndim == 1 and v.size and v.dtype.kind in "biuUS",
        name + " requires integer, Boolean or string IDs",
    )
    if v.dtype.kind in "SU":
        _need(
            not isinstance(a, (list, tuple)) or all(type(x) in (str, bytes) for x in a),
            "mixed label types",
        )
    return v


def _clusters(groups, deltas):
    _need(len(groups) == len(deltas), "unaligned groups")
    # Fast path for contiguous unique scene IDs, including balanced panels.
    if groups.dtype.kind in "iu" and len(groups) > 1 and (groups[1:] >= groups[:-1]).all():
        at = np.flatnonzero(np.concatenate(([True], groups[1:] != groups[:-1])))
        delta = np.add.reduceat(deltas, at)
        size = np.diff(np.append(at, len(groups)))
        return delta.astype(np.int64), size
    _, ix, count = np.unique(groups, return_inverse=True, return_counts=True)
    delta = np.bincount(ix, weights=deltas, minlength=len(count)).astype(np.int64)
    return delta, count


def _exact_small(delta, probs):
    """Integer polynomial convolution without floating-point powers."""
    pop = Counter(delta.tolist())
    n = len(delta)
    hist = {0: 1}
    for _ in range(n):
        next_ = {}
        for i, v in hist.items():
            for j, w in pop.items():
                next_[i + j] = next_.get(i + j, 0) + v * w
        hist = next_
    rank = np.array(sorted(hist))
    accumulated = 0
    idx = []
    nall = n**n
    todo = [Fraction(str(float(p))) for p in probs]
    for v in rank.tolist():
        accumulated += hist[v]
        while todo and accumulated * todo[0].denominator >= nall * todo[0].numerator:
            idx.append(v)
            todo.pop(0)
    return idx


def _smooth(m):
    # A 5-smooth FFT avoids wasting half the buffer just past a power of two.
    size = 1 << (m - 1).bit_length()
    p = 1
    while p < size:
        t = p
        while t < size:
            size = min(size, t << ((m - 1) // t).bit_length())
            t *= 3
        p *= 5
    return size


def _integer_power(x, n):
    """Avoid complex exp/log for integer powers, especially near zero."""
    power = x.copy()
    for bit in bin(n)[3:]:
        np.multiply(power, power, out=power)
        if bit == "1":
            np.multiply(power, x, out=power)
    return power


def _lattice(delta, probs, max_bytes, compact=False):
    n = len(delta)
    lo = int(delta.min())
    hi = int(delta.max())
    if hi == lo:
        return [lo * n, lo * n], dict(method="constant", support=1)
    step = int(np.gcd.reduce(delta - lo))
    shifted = (delta - lo) // step
    m = int(shifted.max()) * n + 1
    if n <= 24 and m * len(np.unique(delta)) * n < 160000 and m * 384 <= max_bytes:
        return _exact_small(delta, probs), dict(method="integer polynomial", support=m)
    # Optional shorter Fourier grid. The sum of n independent selections
    # from [0,span] has mean sum(shifted). Hoeffding's two-sided bound
    # places <=2^-56 outside this window. Cyclic wrap changes any CDF
    # value by at most that probability, apart from floating-point error.
    span = int(shifted.max())
    start, end = 0, m
    if compact:
        mu = int(shifted.sum())
        r = math.ceil(span * math.sqrt(0.5 * n * 57 * math.log(2))) + 1
        start, end = max(0, mu - r), min(m, mu + r + 1)
    shortened = start > 0 or end < m
    size = _smooth(end - start)
    if size < span + 1 or size >= m:
        start, end, shortened = 0, m, False
        size = _smooth(m)
    _need(max_bytes >= size * 112, "distribution exceeds memory budget")
    dist = np.bincount(shifted).astype(np.float64) / n
    spectrum = np.fft.rfft(dist, n=size)
    mass = np.fft.irfft(_integer_power(spectrum, n), n=size)
    if start:
        mass = np.roll(mass, -start)
    width = end - start
    neg = float(-mass[:width].clip(max=0.0).sum())
    outside = float(np.abs(mass[width:]).sum())
    positive = np.maximum(0.0, mass[:width])
    error = neg + outside + abs(float(positive.sum()) - 1.0)
    _need(error < 1e-7, "unstable probability convolution")
    positive /= positive.sum()
    cdf = positive.cumsum()
    cdf[-1] = 1.0
    idx = cdf.searchsorted(probs, side="left")
    # A cutoff exactly on a CDF step may move with roundoff. Report that.
    distance = min(float(np.abs(cdf - p).min()) for p in probs)
    ambiguous = distance <= max(1.0e-12, 16.0 * error, 64.0 * np.finfo(float).eps * n)
    if shortened and ambiguous:
        return _lattice(delta, probs, max_bytes, False)
    return (lo * n + (idx + start) * step).tolist(), dict(
        method="lattice FFT",
        support=m,
        stride=step,
        grid=size,
        tail_bound=2.0**-56 if shortened else 0.0,
        mass_error=error,
        near_boundary=bool(ambiguous),
    )


def _sample(delta, size, probs, draws, seed, max_bytes):
    """Collapse identical (change, count) pairs. Exactly the same sampling law
    as drawing cluster IDs with replacement. Random sequences differ.
    """
    types, c = np.unique(np.stack([delta, size], 1), axis=0, return_counts=True)
    block = min(draws, (max_bytes - 64 * draws) // (32 * len(c) + 64))
    _need(block > 0, "resampling exceeds budget")
    n = len(delta)
    out = np.empty(draws, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for i in range(0, draws, block):
        # Each row counts how often every type of cluster was sampled.
        q = rng.multinomial(n, c / n, size=min(draws - i, block))
        p = q @ types
        out[i : i + block] = p[:, 0] / p[:, 1]
    out.sort()
    return [float(out[max(0, math.ceil(p * draws) - 1)]) for p in probs], dict(
        method="multinomial", categories=len(c), draws=draws, seed=seed
    )


def paired(
    before,
    after,
    groups,
    *,
    confidence=0.95,
    draws=20000,
    seed=207,
    max_bytes=128 * 1024**2,
    method="auto",
):
    """Boolean before/after grade per observation. Preserve row identities.

    If the groups have unequal sizes, the denominator of an ordinary
    case-weighted bootstrap is random. In that case use multinomial
    sampling, never a shortcut assuming equal cluster weights. Method
    'lattice' explicitly rejects unequal sizes. The budget covers main
    distribution buffers, not inputs, indexing or FFT library scratch.
    """
    a, b = _array(before, "before"), _array(after, "after")
    g = _array(groups, "groups")
    _need(
        a.dtype == b.dtype == np.bool_
        and a.shape == b.shape == g.shape
        and type(confidence) in (int, float)
        and 0.01 < confidence < 1.0 - 1.0e-8
        and type(draws) is int
        and 100 <= draws <= 100000000
        and type(seed) is int
        and 0 <= seed < 2**64
        and type(max_bytes) is int
        and max_bytes >= 1024
        and method in ("auto", "lattice", "sample"),
        "invalid grade vectors or sampling design",
    )
    delta, count = _clusters(g, b.astype(np.int64) - a)
    n = len(delta)
    _need(n >= 2, "need independent clusters for uncertainty")
    equal = bool((count == count[0]).all())
    _need(equal or method != "lattice", "cluster sizes differ")
    p = float((1 - Fraction(str(confidence))) / 2)
    probs = (p, 1.0 - p)
    if equal and method != "sample":
        raw, info = _lattice(delta, probs, max_bytes, method == "auto")
        limits = [v / len(a) for v in raw]
    else:
        limits, info = _sample(delta, count, probs, draws, seed, max_bytes)
    old, new = int(a.sum()), int(b.sum())
    won = np.flatnonzero(b & ~a).tolist()
    lost = np.flatnonzero(a & ~b).tolist()
    return dict(
        n=len(a),
        groups=n,
        before=old,
        after=new,
        gained=won,
        lost=lost,
        points=round(100.0 * (new - old) / len(a), 6),
        interval=[round(100.0 * z, 6) for z in limits],
        confidence=confidence,
        clusters=dict(
            min=int(count.min()),
            max=int(count.max()),
            small=n < 20,
            helped=int((delta > 0).sum()),
            hurt=int((delta < 0).sum()),
            same=int((delta == 0).sum()),
        ),
        **info,
    )


def paired_labels(reference, candidate, truth, groups, **options):
    """Discrete labels only. For free text, score meaning independently first."""
    a, b, y = [
        _array(z, k)
        for z, k in [(reference, "reference"), (candidate, "candidate"), (truth, "truth")]
    ]
    _need(
        a.shape == b.shape == y.shape and a.dtype.kind == b.dtype.kind == y.dtype.kind,
        "unaligned answers or different label types",
    )
    obj = paired(a == y, b == y, groups, **options)
    obj["changed"] = int((a != b).sum())
    return obj


def repeated(before, after, groups, *, ids=None, **options):
    """Boolean matrices [schedules,cases]. Keep the union of prior wins.
    Match IDs and schedule order before calling. Report uncertainty on
    distinct all-schedule successes, never on duplicated trial counts.
    """
    a, b = np.asarray(before), np.asarray(after)
    _need(
        a.dtype == b.dtype == np.bool_ and a.ndim == 2 and len(a) > 0 and a.shape == b.shape,
        "aligned Boolean schedules required",
    )
    n = a.shape[1]
    k = np.arange(n) if ids is None else _array(ids, "ids")
    _need(len(k) == n and len(np.unique(k)) == n, "nonunique or missing identity")
    x, y = a.all(0), b.all(0)
    u, v = a.any(0), b.any(0)
    effect = paired(x, y, groups, **options)

    def pos(z):
        return k[z].tolist()

    return dict(
        effect=effect,
        layouts=len(a),
        cases=n,
        old_any=int(u.sum()),
        new_any=int(v.sum()),
        reliable_new=pos(y & ~u),
        lost_ever=pos(u & ~y),
        freshly_lost=pos((a & ~b).any(0)),
        before_unstable=pos(u & ~x),
        after_unstable=pos(v & ~y),
        passes=bool((~u | y).all()),
    )


class Cohort:
    """Shared reference, grade key and integer group mapping for many trials.

    These are fixed independent inputs. Each candidate must supply one
    decision per original case, in that same order. Use stability.align
    to match shuffled identities before calling. No candidate is cached.
    """

    def __init__(self, reference, truth, groups):
        a, y, g = [
            _array(z, k)
            for z, k in [(reference, "reference"), (truth, "truth"), (groups, "groups")]
        ]
        _need(
            a.shape == y.shape == g.shape and a.dtype.kind == y.dtype.kind, "unaligned observations"
        )
        self._reference = a.copy()
        self._truth = y.copy()
        self._ok = a == y
        self._groups = np.unique(g, return_inverse=True)[1]
        _need(int(self._groups.max()) >= 1, "need at least two groups")
        for arr in (self._reference, self._truth, self._ok, self._groups):
            arr.flags.writeable = False

    def score(self, candidate, **options):
        b = _array(candidate, "candidate")
        _need(
            self._reference.shape == b.shape and b.dtype.kind == self._truth.dtype.kind,
            "wrong candidate",
        )
        obj = paired(self._ok, b == self._truth, self._groups, **options)
        obj["changed"] = int((b != self._reference).sum())
        return obj
