"""Intervals for alternative correct answers along an affine edit path.

Several answers can be valid for one decision. The leading valid answer
can switch as the edit grows. One interval per token is then insufficient.
Union intervals over synonyms first, then intersect across every decision
in a case. Conflicting protected groups block selection. Keep labels and
activations independent of the release test.
"""

from __future__ import annotations
from dataclasses import dataclass
from bisect import bisect_right, bisect_left
from math import isfinite
import torch
from .graft import _require
from .frontier import windows
from .ranking import _matrix, _accept, _expand
from .systems import finite


def _union(parts):
    result = []
    for a, b in sorted(parts):
        if a > b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return tuple(result)


def _both(left, right):
    i = j = 0
    pairs = []
    while i < len(left) and j < len(right):
        a, b = left[i]
        u, v = right[j]
        if a <= v and u <= b:
            pairs.append((max(a, u), min(b, v)))
        if b <= v:
            i += 1
        else:
            j += 1
    return tuple(pairs)


def _inside(row, t):
    return any(a <= t <= b for a, b in row)


def _probe(v):
    return type(v) in (float, int) and isfinite(v) and 0 <= v <= 1


@dataclass(frozen=True)
class Regions:
    ids: tuple[int, ...]
    ranges: tuple
    required: tuple[bool, ...]
    before: tuple[bool, ...]

    def __post_init__(self):
        _require(
            type(self.ids) is tuple
            and self.ids
            and all(type(v) is int for v in self.ids)
            and self.ids == tuple(sorted(set(self.ids)))
            and all(
                type(t) is tuple and len(t) == len(self.ids)
                for t in (self.ranges, self.required, self.before)
            )
            and all(type(v) is bool for v in self.required + self.before),
            "bad groups",
        )
        for parts in self.ranges:
            _require(
                type(parts) is tuple
                and all(
                    type(p) is tuple and len(p) == 2 and all(_probe(v) for v in p) and p[0] <= p[1]
                    for p in parts
                )
                and _union(parts) == parts,
                "need sorted disjoint closed ranges",
            )

    def at(self, strength):
        _require(_probe(strength), "strength must be in [0,1]")
        return tuple(_inside(r, strength) for r in self.ranges)

    def grouped(self, group, *, required=None):
        """Intersect complete groups once, reusing the decision intervals.

        group labels and any explicit guards must follow the order of
        self.ids. With no explicit guards, protect every complete group
        originally correct. Pass required=self.required to lift every
        protected decision into a required group instead.
        """
        labels = tuple(group)
        must = None if required is None else tuple(required)
        _require(
            len(labels) == len(self.ids)
            and all(type(i) is int for i in labels)
            and (must is None or len(must) == len(labels) and all(type(v) is bool for v in must)),
            "invalid grouping or guards",
        )
        units = {}
        wins = {}
        keep = {}
        for i, (k, row, b) in enumerate(zip(labels, self.ranges, self.before, strict=True)):
            units[k] = _both(units[k], row) if k in units else row
            wins[k] = wins.get(k, True) and b
            if must is not None:
                keep[k] = keep.get(k, False) or must[i]
        ids = tuple(sorted(units))
        return Regions(
            ids, *(tuple(d[k] for k in ids) for d in (units, wins if must is None else keep, wins))
        )

    def _ends(self, protected):
        pairs = [
            pair
            for keep, parts in zip(self.required, self.ranges)
            if keep or not protected
            for pair in parts
        ]
        return sorted(a for a, _ in pairs), sorted(b for _, b in pairs)

    def counts(self, levels):
        """Stream (correct, missing required) for each candidate strength."""
        a, b = self._ends(False)
        c, d = self._ends(True)
        num = sum(self.required)
        for t in levels:
            _require(_probe(t), "strength must be in [0,1]")
            yield (
                bisect_right(a, t) - bisect_left(b, t),
                num - bisect_right(c, t) + bisect_left(d, t),
            )

    def protected(self):
        safe = ((0.0, 1.0),)
        for k, keep, r in zip(self.ids, self.required, self.ranges):
            if keep:
                safe = _both(safe, r)
                if not safe:
                    return dict(status="conflict", ranges=(), first_blocking=k)
        return dict(status="open", ranges=safe, first_blocking=None)

    def best(self, *, within=None):
        """Widest interior among global maxima, including isolated safe points.

        For example, a protected synonym may lose its lead in the middle
        and regain it at high strength. Both allowed regions are explored.
        """
        protection = self.protected()
        if within is not None:
            _require(
                type(within) is tuple
                and all(
                    type(p) is tuple and len(p) == 2 and all(_probe(v) for v in p) and p[0] <= p[1]
                    for p in within
                )
                and within == _union(within),
                "need sorted disjoint additional protected ranges",
            )
            protection["ranges"] = _both(protection["ranges"], within)
            protection["additional"] = True
        if not protection["ranges"]:
            return dict(status="conflict", safe=protection)
        edges = sorted(
            {
                0.0,
                1.0,
                *(v for parts in (*self.ranges, protection["ranges"]) for p in parts for v in p),
            }
        )
        values = [(v, 0.0) for v in edges]
        for a, b in zip(edges, edges[1:]):
            p = a + (b - a) * 0.5
            if a < p < b:
                values.append((p, b - a))
        measurements = self.counts(k for k, _ in values)
        left = [v for v, _ in protection["ranges"]]

        def allowed(t):
            i = bisect_right(left, t) - 1
            return i >= 0 and t <= protection["ranges"][i][1]

        best = max(
            (yes, width, -t)
            for (t, width), (yes, bad) in zip(values, measurements, strict=True)
            if bad == 0 and allowed(t)
        )
        good, width, neg = best
        strength = abs(neg)
        keep = self.at(strength)
        _require(
            good == sum(keep) and all(t or not m for t, m in zip(keep, self.required)),
            "event sweep failed verification",
        )
        return dict(
            status="selected",
            strength=strength,
            width=width,
            fragile=width == 0,
            correct=good,
            total=len(keep),
            safe=protection,
            protected=sum(self.required),
            gained=[i for i, b, a in zip(self.ids, self.before, keep) if a and not b],
            lost=[i for i, b, a in zip(self.ids, self.before, keep) if b and not a],
        )


@torch.no_grad()
def alternatives(
    start, end, accepted, *, group=None, required=None, margin=0.001, max_bytes=256 * 1024**2
):
    """One or more correct options for every fixed decision.

    In a Boolean mask, True accepts the option. An integer class vector
    is also allowed. Groups and required behave as in frontier.windows.
    The baseline uses actual argmax with first-index ties. A proposed
    strength must also maintain the requested positive margin.
    For a single valid class per row, frontier.windows is faster.
    """
    _require(
        _matrix(start)
        and _matrix(end)
        and start.shape == end.shape
        and start.device == end.device
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid score matrices or budget",
    )
    n, c = start.shape

    def vec(x, dtype):
        return (
            isinstance(x, torch.Tensor)
            and x.shape == (n,)
            and x.dtype == dtype
            and x.device == start.device
        )

    _require(
        (group is None or vec(group, torch.long))
        and (required is None or vec(required, torch.bool))
        and n * (512 + 8 * c) <= max_bytes,
        "bad groups, guards or workspace",
    )
    ok = _accept(accepted, start)
    total = int(ok.sum())
    _require(
        8 * (18 * total * c + 128 * total + 128 * n) <= max_bytes,
        "alternative class panel exceeds budget",
    )
    margin = _expand(margin, n, start)
    _require((margin > 0).all(), "positive margin required")
    prior = ok.gather(1, start.argmax(1, keepdim=True)).flatten().tolist()
    if total == n:
        rec = windows(
            start,
            end,
            ok.long().argmax(1),
            group=group,
            required=required,
            margin=margin,
            max_bytes=max_bytes,
        )
        tag = list(range(n)) if group is None else group.tolist()
        missing = {i for i, b in zip(tag, prior) if not b}
        return Regions(
            tuple(rec.ids.tolist()),
            tuple(
                ((a, b),) if a <= b else () for a, b in zip(rec.lower.tolist(), rec.upper.tolist())
            ),
            tuple(rec.requires.tolist()),
            tuple(i not in missing for i in rec.ids.tolist()),
        )
    r, y = ok.nonzero().T
    valid = ok[r]

    def slack(v):
        v = v.double()
        z = v[r, y, None] - v[r] - margin[r, None]
        z.masked_fill_(valid, 0.0)
        _require(finite(z), "class difference overflow")
        return z

    v, z = slack(start), slack(end)
    bad = ((v < 0) & (z < 0)).any(1)
    scale = torch.maximum(v.abs(), z.abs())
    scale.masked_fill_(scale == 0, 1.0)
    p = v.abs() / scale
    cross = p / (p + z.abs() / scale).clamp_min_(1.0)
    lo = cross.masked_fill(v >= 0, 0.0).amax(1).masked_fill(bad, 2.0)
    hi = cross.masked_fill(z >= 0, 1.0).amin(1)
    rows = [[] for _ in range(n)]
    for i, a, b in zip(r.tolist(), lo.tolist(), hi.tolist()):
        if a <= b:
            rows[i].append((a, b))
    units = {}
    wins = {}
    must = {}
    current = prior if required is None else required.tolist()
    for i, k in enumerate(range(n) if group is None else group.tolist()):
        parts = _union(rows[i])
        units[k] = _both(units[k], parts) if k in units else parts
        wins[k] = wins.get(k, True) and prior[i]
        must[k] = must.get(k, False) or current[i]
    if required is None:
        must = wins
    ids = tuple(sorted(units))
    return Regions(ids, *(tuple(d[k] for k in ids) for d in (units, must, wins)))
