"""Fit a small set of additional directions without covering any protected negative.

One row per positive which still needs support, and all known negative
controls. The score of a proposed direction on a positive is its distance
above the highest-scoring negative in that unit direction. Search for the
largest minimum score attainable by a limited number of these directions.

A threshold query reduces to set cover. Packed rows avoid enumerating
every panel of voters. Every negative constrains every voter. Each
positive needs one full-strength voter. This is a finite-bank result,
conditional on the labeled activations. It gives no bound on a new input
or a hidden state after earlier weights change.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from .committee import Committee
from .object_store import require
from .systems import finite
from .stateflow import _tensor


@dataclass(frozen=True)
class Cover:
    chosen: tuple[int, ...]
    lower: float
    upper: float
    stats: dict


class _Limit(Exception):
    pass


def _pack(a):
    return [
        int.from_bytes(row.tobytes(), "little") for row in np.packbits(a, axis=1, bitorder="little")
    ]


def _solve(active, k, budget):
    """Return a feasible index tuple, None if proven impossible, or raise _Limit."""
    n, width = active.shape
    present = np.flatnonzero(active.any(0))
    if not len(present) or not active.any(1).all():
        return None
    bits = _pack(active[:, present].T)
    # For identical sets prefer the first original direction.
    convert = {}
    for j, b in enumerate(bits):
        if b:
            convert.setdefault(b, int(present[j]))
    if not convert:
        return None
    masks = list(convert)
    original = list(convert.values())
    target = (1 << n) - 1
    if target in convert:
        return (convert[target],)
    if k == 1:
        return None
    # Each unmet row with the fewest options drives the next branch.
    ids = _pack(active[:, original])
    if 0 in ids:
        return None
    order = sorted(range(n), key=lambda i: ids[i].bit_count())

    def find(left, limit):
        if not left:
            return ()
        if not limit:
            return None
        if budget[0] <= 0:
            raise _Limit
        budget[0] -= 1
        best = 0
        for j, mask in enumerate(masks):
            count = (left & mask).bit_count()
            if count == left.bit_count():
                return (original[j],)
            best = max(count, best)
        if limit == 1 or limit * best < left.bit_count():
            return None
        anchor = next(i for i in order if (left >> i) & 1)
        pool = ids[anchor]
        branches = {}
        while pool:
            bit = pool & -pool
            j = bit.bit_length() - 1
            branches.setdefault(left & ~masks[j], j)
            pool -= bit
        # If the same (or less) work is left after another branch, drop
        # this branch. Cap the dominance scan on very large near-tie sets.
        front = []
        for work, j in sorted(branches.items(), key=lambda item: item[0].bit_count()):
            if any((earlier & work) == earlier for earlier in front):
                continue
            if len(front) < 64:
                front.append(work)
            tail = find(work, limit - 1)
            if tail is not None:
                return (original[j],) + tail
        return None

    return find(target, k)


def _peak(data, ceilings, limit, high):
    # Force the hardest remaining row first. Use the last slot to
    # maximize the minimum over the entire remaining uncovered set.
    # Greedy failure here supplies no evidence of impossibility.
    pending = ceilings.copy()
    hits = []
    best = None
    for step in range(limit):
        if step + 1 == limit:
            last = data[np.isfinite(pending)].min(0)
            j = int(last.argmax())
            if last[j] < high:
                return None
        else:
            row = int(pending.argmin())
            j = int(data[row].argmax())
        hits.append(j)
        column = data[:, j]
        best = column if best is None else np.maximum(best, column)
        if best.min() >= high:
            return tuple(hits), best
        pending[column >= high] = np.inf
    return None


@torch.no_grad()
def strongest(gaps, *, limit=4, max_nodes=100_000, max_bytes=512 * 1024**2, engine="portable"):
    """Maximize the worst row's best selected column. Input [positive, candidate].

    lower is always attained by chosen. Exactness is reported separately
    from avoiding an uncovered positive. max_nodes is a shared branch
    budget. Exhaustion returns a verified interval, never an impossibility
    claim. Ties can have several solutions of different cardinalities.
    Optional engine='numba' compiles a search for up to 63 rows and a
    limit of three. Outside that geometry it uses the portable search.
    """
    require(
        isinstance(gaps, torch.Tensor)
        and gaps.device.type == "cpu"
        and gaps.layout == torch.strided
        and gaps.is_floating_point()
        and gaps.ndim == 2
        and min(gaps.shape) > 0
        and type(limit) is int
        and 1 <= limit <= 64
        and type(max_nodes) is int
        and max_nodes >= 1
        and type(max_bytes) is int,
        "invalid coverage search",
    )
    n, m = gaps.shape
    k = min(n, m, limit)
    need = 48 * n * m + 512 * (n + m) + k * m * (152 + (n + 3) // 4)
    require(max_bytes >= need, "coverage workspace exceeds budget")
    data = gaps.detach().to(torch.float64).contiguous().resolve_neg().numpy()
    require(engine in ("portable", "numba"), "unsupported solver")
    if engine == "numba" and n <= 63 and k <= 3:
        from .support_cpu import run

        ids, low, up, mask, calls, nodes = run(data, k, min(max_nodes, 2**62))
        pick = tuple(int(j) for j in ids if j >= 0)
        require(
            1 <= len(set(pick)) == len(pick) <= k and all(j < m for j in pick), "invalid candidate"
        )
        stats = dict(
            positives=n,
            candidates=m,
            limit=limit,
            used=len(pick),
            exact=low == up,
            engine="numba",
            nodes=nodes,
            probes=calls,
            estimate=need,
            bottlenecks=[i for i in range(n) if (mask >> i) & 1],
        )
        return Cover(pick, low, up, stats)
    ceilings = data.max(1)
    require(
        math.isfinite(float(ceilings.max())) and math.isfinite(float(data.min())),
        "nonfinite coverage scores",
    )
    high = float(ceilings.min())
    if 1 < k <= max_nodes:
        peak = _peak(data, ceilings, k, high)
        if peak is not None:
            pick, achieved = peak
            require(
                len(set(pick)) == len(pick) and float(achieved.min()) == high,
                "coverage consistency",
            )
            stats = dict(
                positives=n,
                candidates=m,
                limit=limit,
                used=len(pick),
                exact=True,
                nodes=0,
                probes=1,
                estimate=need,
                bottlenecks=np.flatnonzero(achieved == high).tolist(),
                ceiling_reached=True,
            )
            return Cover(pick, high, high, stats)
    # A single legal column gives a lower bound, independent column
    # choices for every row give an upper bound. Restrict to observed gaps.
    minima = data.min(0)
    pick = (int(minima.argmax()),)
    low = float(minima[pick[0]])
    if k == 1:
        high = low
    # Try the analytic upper bound before sorting all candidate gaps.
    # If it is feasible, even the unrestricted optimum cannot do better.
    scores = (low, high)
    a, b = 0, int(high > low)
    budget = [max_nodes]
    tries = 0
    while a < b:
        mid = (a + b + 1) // 2
        tries += 1
        try:
            seen = _solve(data >= scores[mid], k, budget)
        except _Limit:
            break
        if seen is None:
            if tries == 1:
                scores = np.unique(data[(data >= low) & (data < high)])
                b = len(scores) - 1
            else:
                b = mid - 1
        else:
            pick = seen
            a = mid
    achieved = data[:, list(pick)].max(1)
    lower = float(achieved.min())
    upper = float(scores[b])
    require(
        lower >= scores[a] and lower <= upper and len(set(pick)) == len(pick) <= k,
        "inconsistent cover",
    )
    stats = dict(
        positives=n,
        candidates=m,
        limit=limit,
        used=len(pick),
        exact=lower == upper,
        nodes=max_nodes - budget[0],
        probes=tries,
        estimate=need,
        bottlenecks=np.flatnonzero(achieved == lower).tolist(),
    )
    return Cover(pick, lower, upper, stats)


@dataclass(frozen=True)
class Extension:
    cover: Cover
    added: Committee | None
    report: dict


@torch.no_grad()
def extend(
    on,
    off,
    weights,
    *,
    limit=4,
    transition=0.20,
    minimum=0.0,
    max_nodes=100_000,
    max_bytes=1024**3,
    engine="portable",
):
    """Fit only the additional committee. Fold it by concatenating rows.

    on is the group requiring full strength. off is all negative controls.
    Inputs are CPU matrices. Directions are normalized and rounded to fp32
    before scoring. Score geometry uses double precision. Final checks use
    the actual fp32 committee. Reported radius concerns real arithmetic on
    the rounded parameters, up to numerical measurement error.
    """
    require(
        all(_tensor(x, 2) and x.device.type == "cpu" for x in (on, off, weights))
        and on.size(1) == off.size(1) == weights.size(1)
        and type(max_bytes) is int
        and all(type(t) in (int, float) and math.isfinite(t) for t in (transition, minimum))
        and 0.0 < transition < 1.0
        and minimum >= 0.0,
        "invalid directional extension",
    )
    n, d = on.shape
    m, k = len(off), len(weights)
    need = 8 * ((2 * m + 2 * n + 4 * k) * d + 4 * (m + n) * k + 8 * (m + n + k))
    require(need < max_bytes, "directional scan exceeds workspace")
    w = weights.detach().double()
    length = w.norm(dim=1)
    require(finite(length) and length.min() > 0.0, "zero or overflowing direction")
    w = (w / length[:, None]).float().double()
    length = w.norm(dim=1)
    bad, idx = (off.double() @ w.T).max(0)
    gaps = (on.double() @ w.T - bad) / length
    proof = strongest(
        gaps, limit=limit, max_nodes=max_nodes, max_bytes=max_bytes - need, engine=engine
    )
    report = dict(
        status="unresolved",
        lower=proof.lower,
        upper=proof.upper,
        selected=list(proof.chosen),
        search=proof.stats,
        estimate=need + proof.stats["estimate"],
        positives=n,
        negatives=m,
    )
    if proof.upper <= minimum:
        report["status"] = "blocked"
        return Extension(proof, None, report)
    if proof.lower <= minimum:
        return Extension(proof, None, report)
    j = list(proof.chosen)
    distance = length[j] * proof.lower
    band = torch.stack(
        [
            bad[j] + distance * ((1.0 - transition) / 2.0),
            bad[j] + distance * ((1.0 + transition) / 2.0),
        ],
        1,
    ).float()
    report.update(status="precision", negative_witness=idx[j].tolist())
    if not (
        finite(band)
        and finite(band[:, 1] - band[:, 0])
        and (band[:, 0] < band[:, 1]).all()
        and finite(on.float())
        and finite(off.float())
    ):
        return Extension(proof, None, report)
    voter = Committee(w[j], band)
    a, b = voter(on[None]), voter(off[None])
    margin_on = (((on.double() @ w[j].T - band[:, 1].double()) / length[j]).amax(1)).min()
    margin_off = ((band[:, 0].double() - bad[j]) / length[j]).min()
    guard = float(torch.minimum(margin_on, margin_off))
    if math.isfinite(guard) and guard > 0 and (a == 1.0).all() and (b == 0.0).all():
        report.update(status="verified", radius=guard)
        return Extension(proof, voter, report)
    return Extension(proof, None, report)
