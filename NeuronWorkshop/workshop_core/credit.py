"""Exact Shapley intervals for sparse binary experiments, including pairwise credit differences.

For each switch, an absent context with k members has coefficient
-1 / (n * C(n-1,k)). The same context with the switch present has the
opposite coefficient. Untested binary outcomes are free to vary independently.
The minimum sets each unknown to 1 on negative coefficients and 0 on positive
ones. The maximum reverses those choices. Each endpoint is attainable for
that one question and contrast. Different endpoints need not hold together.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import combinations
from .common import name_ok, require, as_int


def _read(labels, levels):
    n = len(labels)
    require(
        type(labels) in (list, tuple)
        and 0 < n <= 4096
        and len({name_ok(x) for x in labels}) == n,
        "Choose 1 to 4096 distinct groups",
    )
    require(
        type(levels) is dict and len(levels) * n <= 32_000_000,
        "Choose a smaller binary experiment",
    )
    for mask, outcome in levels.items():
        require(
            type(mask) is str
            and len(mask) == n
            and not set(mask) - set("01")
            and type(outcome) in (int, bool)
            and outcome in (0, 1),
            "Supply complete masks with observed binary grades",
        )
    return n


def _ratio(x, y, lower):
    # Round away from the interval to avoid falsely narrowing a rational bound.
    exact = Fraction(x, y)
    v = float(exact)
    if lower and v > exact:
        return math.nextafter(v, -math.inf)
    if not lower and v < exact:
        return math.nextafter(v, math.inf)
    return v


def _interval(lo, hi, den):
    require(-den <= lo <= hi <= den, "Inconsistent evidence")
    state = (
        "positive"
        if lo > 0
        else "negative"
        if hi < 0
        else "zero"
        if lo == hi == 0
        else ("nonnegative" if lo == 0 else "nonpositive" if hi == 0 else "unresolved")
    )
    return dict(
        low=_ratio(lo, den, True),
        high=_ratio(hi, den, False),
        direction=state,
        low_units=str(lo),
        high_units=str(hi),
        units=str(den),
        exact=lo == hi,
    )


def binary_bounds(labels, levels, *, contrasts=()):
    """Bound individual credit and signed credit differences without filling in a missing score.

    A mask is a left-to-right string. The first character refers to labels[0].
    Pass contrasts=[("A","B")] to bound credit(A) minus credit(B) directly.
    Denominators and integer endpoints are exact decimal strings for portability.
    """
    n = _read(labels, levels)
    measured = [(mask, mask.count("1"), int(x)) for mask, x in levels.items()]

    def weight(k):
        return n * math.comb(n - 1, k)

    needed = {k for _, m, _ in measured for k in (m - 1, m) if 0 <= k < n}
    scales = {k: weight(k) for k in needed}
    den = math.lcm(*scales.values())
    units = {k: den // v for k, v in scales.items()}
    lower = [-den] * n
    upper = [den] * n
    for mask, m, y in measured:
        on, off = units.get(m - 1, 0), units.get(m, 0)
        for i, bit in enumerate(mask):
            if (bit == "1") == bool(y):
                lower[i] += on if y else off
            else:
                upper[i] -= off if y else on
    rows = [
        dict(name=name, **_interval(lo, hi, den))
        for name, lo, hi in zip(labels, lower, upper)
    ]
    require(
        type(contrasts) in (list, tuple)
        and len(contrasts) <= 65536
        and len(contrasts) * len(measured) <= 32_000_000,
        "Use fewer pair contrasts",
    )
    index = {name: i for i, name in enumerate(labels)}
    pairs = []
    for pair in contrasts:
        require(
            type(pair) in (list, tuple)
            and len(pair) == 2
            and pair[0] != pair[1]
            and all(x in index for x in pair),
            "Choose distinct, known contrast groups",
        )
        i, j = map(index.get, pair)
        lo, hi = -den, den
        for mask, m, y in measured:
            if mask[i] == mask[j]:
                continue
            # Roles differ. The two opposite terms add. Same-bit terms cancel.
            step = units[m - 1] + units[m]
            if (mask[i] == "1") == bool(y):
                lo += step
            else:
                hi -= step
        pairs.append(dict(left=pair[0], right=pair[1], **_interval(lo, hi, den)))
    return dict(
        measured=len(levels),
        total=str(1 << n),
        unmeasured=str((1 << n) - len(levels)),
        groups=rows,
        contrasts=pairs,
    )


def next_tests(labels, levels, candidates, *, focus=None, limit=10):
    """Rank unmeasured masks by the guaranteed reduction in selected interval widths.

    This optimizes information about credit. It predicts neither a correct
    answer nor a successful edit. Only the supplied candidate pool is ranked.
    """
    n = _read(labels, levels)
    as_int(limit, "limit", 1, 500)
    if focus is None:
        focus = labels
    require(
        type(focus) in (list, tuple)
        and focus
        and len(set(focus)) == len(focus)
        and set(focus) <= set(labels),
        "Choose distinct known focus groups",
    )
    indices = [labels.index(t) for t in focus]
    seen = set()
    pool = []
    cache = {}

    def denominator(k):
        if k not in cache:
            cache[k] = n * math.comb(n - 1, k) if 0 <= k < n else 1
        return cache[k]

    for mask in candidates:
        require(
            (len(seen) + 1) * n <= 32_000_000
            and type(mask) is str
            and len(mask) == n
            and not set(mask) - set("01"),
            "Invalid candidate mask or pool too large",
        )
        if mask in levels or mask in seen:
            continue
        seen.add(mask)
        k = mask.count("1")
        on = sum(mask[i] == "1" for i in indices)
        gain = Fraction(on, denominator(k - 1)) + Fraction(
            len(indices) - on, denominator(k)
        )
        pool.append((gain, mask))
    pool.sort(key=lambda v: (-v[0], v[1]))
    return [
        dict(
            mask=m,
            width_reduction=float(g),
            numerator=str(g.numerator),
            denominator=str(g.denominator),
        )
        for g, m in pool[:limit]
    ]


def priority(labels, occupied, *, limit=1):
    """Return unused masks with maximum total binary-credit interval contraction.

    Each endpoint mask resolves one unit of total width. For cardinality k in
    1..n-1, it resolves exactly 2 / C(n,k) units if the new grade is usable.
    Search outer shells first. No assignment of missing grades is needed.
    """
    n = _read(labels, {})
    as_int(limit, "limit", 1, 500)
    seen = set(occupied)
    require(
        all(type(m) is str and len(m) == n and not set(m) - set("01") for m in seen),
        "Invalid tested mask",
    )
    selected = []
    for radius in range(n // 2 + 1):
        for active in dict.fromkeys((radius, n - radius)):
            count = math.comb(n, active)
            weight = Fraction(1 if active in (0, n) else 2, count)
            ones = active <= n // 2
            for group in combinations(range(n), min(active, n - active)):
                word = ["0" if ones else "1"] * n
                for i in group:
                    word[i] = "1" if ones else "0"
                mask = "".join(word)
                if mask in seen:
                    continue
                selected.append(
                    dict(
                        mask=mask,
                        width_reduction=float(weight),
                        numerator=str(weight.numerator),
                        denominator=str(weight.denominator),
                    )
                )
                if len(selected) == limit:
                    return selected
    return selected
