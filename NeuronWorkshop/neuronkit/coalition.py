"""Attribute a token fork to combinations of edited groups.

Run the same suffix with an independently chosen subset of edited groups.
Compare both directions, including how a hypothesis behaves in the other
model's cache. Never infer sufficiency from attribution scores alone.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from .graft import _require


def forks(reference, candidate, stops=()):
    """First token divergence on each common prefix. Ignore all tokens after EOS."""
    _require(
        len(reference) == len(candidate) > 0 and all(type(v) is int for v in stops),
        "unpaired token streams",
    )

    def clean(row):
        out = []
        for v in row:
            _require(type(v) is int, "integer token IDs required")
            out.append(v)
            if v in stops:
                break
        return out

    answer = []
    for a, b in zip(reference, candidate):
        x, y = clean(a), clean(b)
        p = next((i for i, (s, t) in enumerate(zip(x, y)) if s != t), min(len(x), len(y)))
        answer.append(
            dict(
                same=x == y,
                prefix=p,
                reference=x[p] if p < len(x) else None,
                candidate=y[p] if p < len(y) else None,
                reference_length=len(x),
                candidate_length=len(y),
            )
        )
    return answer


@dataclass(frozen=True)
class Subsets:
    names: tuple
    masks: tuple
    exhaustive: bool

    def members(self, mask):
        _require(type(mask) is int and 0 <= mask < 1 << len(self.names), "invalid mixture")
        return [name for j, name in enumerate(self.names) if mask >> j & 1]


def design(names, *, budget=256, exhaustive=False):
    """Plan the empty set, full set, singletons and their complements, or all subsets."""
    names = tuple(names)
    d = len(names)
    _require(
        0 < d <= 32
        and all(isinstance(x, str) and x.strip() for x in names)
        and len(set(names)) == d
        and type(budget) is int
        and budget > 0
        and type(exhaustive) is bool,
        "invalid groups or budget",
    )
    end = (1 << d) - 1
    if exhaustive:
        _require(end < budget and end < 2**18, "all subsets exceed budget")
        masks = tuple(range(end + 1))
    else:
        masks = tuple(
            dict.fromkeys(
                [0, end] + [1 << j for j in range(d)] + [end ^ (1 << j) for j in range(d)]
            )
        )
        _require(len(masks) <= budget, "paired ablations exceed budget")
    return Subsets(names, masks, len(masks) == end + 1)


def explain(plan, measurements, *, focus):
    """Map mask to (winning token ID, signed margin towards focus).

    The caller must measure logits on the same prefix, requested token and
    cache state. A tie is marked separately. Minimal triggering and rescue
    sets refer to the actual winning token, not a margin sign alone.
    """
    _require(
        isinstance(plan, Subsets)
        and type(focus) is int
        and isinstance(measurements, dict)
        and set(measurements) == set(plan.masks)
        and all(type(k) is int for k in measurements),
        "missing trials",
    )
    n = len(plan.names)
    end = (1 << n) - 1
    token = {}
    margin = {}
    for k, row in measurements.items():
        _require(
            isinstance(row, (tuple, list))
            and len(row) == 2
            and type(row[0]) is int
            and type(row[1]) in (int, float)
            and math.isfinite(row[1]),
            "expected finite margins and IDs",
        )
        token[k], margin[k] = row
        _require(
            margin[k] == 0.0 or (token[k] == focus) == (margin[k] > 0), "score and winner disagree"
        )
    active = {k: token[k] == focus for k in plan.masks}
    singles = []
    for j, name in enumerate(plan.names):
        bit = 1 << j
        singles.append(
            dict(
                group=name,
                alone=token[bit],
                without=token[end ^ bit],
                sufficient=not active[0] and active[bit],
                necessary=active[end] and not active[end ^ bit],
                added=margin[bit] - margin[0],
                removed=margin[end] - margin[end ^ bit],
            )
        )
    result = dict(
        base=token[0],
        candidate=token[end],
        focus=focus,
        delta=margin[end] - margin[0],
        ties=[k for k in plan.masks if margin[k] == 0],
        single=singles,
        exhaustive=plan.exhaustive,
    )
    if plan.exhaustive:
        # Count active submasks in O(n 2^n) even when the effect is not monotone.
        def minimal(restore):
            hits = [int((not active[end ^ k]) if restore else active[k]) for k in range(end + 1)]
            counts = hits.copy()
            for j in range(n):
                bit = 1 << j
                for k in range(end + 1):
                    if k & bit:
                        counts[k] += counts[k ^ bit]
            return [plan.members(k) for k, v in enumerate(hits) if v and counts[k] == 1]

        result["triggers"] = minimal(False)
        result["rescues"] = minimal(True)
        votes = []
        for j in range(n):
            bit = 1 << j
            votes.append(
                math.fsum(
                    (margin[k | bit] - margin[k]) / (n * math.comb(n - 1, k.bit_count()))
                    for k in range(end + 1)
                    if not k & bit
                )
            )
        _require(all(math.isfinite(v) for v in votes), "attribution overflow")
        result["shapley_margin"] = dict(zip(plan.names, votes))
        result["sum_error"] = abs(math.fsum(votes) - result["delta"])
    return result
