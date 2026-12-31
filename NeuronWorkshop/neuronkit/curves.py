"""Search a finite activation blend through three normalizations.

Each score comparison along a line of activation changes is a line plus
a constant times the square root of a nonnegative quadratic. The denominator
of the final normalization cancels when ranking choices. A comparison can
reverse twice between passing endpoints. Find all successful grid ranges
without a forward pass at each grid point. See norm_path.NormPath.line.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import sqrt, isfinite
import torch
from .graft import _require
from .systems import finite
from .ranking import _accept, _expand
from .regions import _union, _both


def _validate(line):
    b, u, v, p, s = line.base, line.anchor, line.step, line.q, line.scale
    _require(
        all(
            isinstance(t, torch.Tensor)
            and t.dtype == torch.double
            and t.device == b.device
            and finite(t)
            for t in (b, u, v, p, s)
        )
        and b.ndim == 2
        and b.size(1) > 1
        and b.shape == u.shape == v.shape
        and s.shape == (len(b),)
        and p.shape == (len(b), 3)
        and s.min() > 0,
        "invalid curve",
    )
    q, g, h = p.unbind(1)
    i = torch.where(h > 0, (-g / h).clamp(0, 1), torch.zeros_like(h))
    floor = q + i * (2 * g + i * h)
    tol = 1.0e-11 * (q + g.abs() * 2 + h)
    # Convexity of the common root follows from q*h>=g**2.
    _require(
        (h >= 0).all()
        and (floor > tol).all()
        and finite(floor)
        and finite(q * h)
        and finite(g.square())
        and ((q * h) * (1 + 1e-10) >= g.square()).all(),
        "nonconvex or ill-conditioned square root",
    )


def _crossing(a, b, c, q, g, h, last, strict):
    """Closed integer intervals with a+b*t+c*sqrt(q+2*g*t+h*t*t) >= 0.

    The same search with strict=True excludes ties. Locate an extremum
    by the monotone derivative. Use comparisons on the unsquared function
    at actual grid points and binary search each monotone piece. This avoids
    spurious roots and cancellation in the quadratic formula.
    """

    def root(t):
        return sqrt(q + t * (2 * g + t * h))

    def pass_at(i):
        t = i / last
        v = a + b * t + c * root(t)
        if not isfinite(v):
            raise ValueError("score comparison overflow")
        return v > 0 if strict else v >= 0

    def rising(i):
        t = i / last
        y = b * root(t) + c * (g + t * h)
        if not isfinite(y):
            raise ValueError("slope overflow")
        return y >= 0 if c >= 0 else y <= 0

    def boundary(lo, hi, flag):
        while lo + 1 < hi:
            m = (lo + hi) // 2
            if flag(m):
                hi = m
            else:
                lo = m
        return hi

    def monotone(i, j):
        a0, a1 = pass_at(i), pass_at(j)
        if a0 and a1:
            return [(i, j)]
        if not (a0 or a1):
            return []
        pivot = boundary(i, j, (lambda m: not pass_at(m)) if a0 else pass_at)
        return [(i, pivot - 1)] if a0 else [(pivot, j)]

    if c == 0 or rising(0) or not rising(last):
        return tuple(monotone(0, last))
    k = boundary(0, last, rising)
    return _combine(monotone(0, k - 1) + monotone(k, last))


def _combine(segments):
    merged = []
    for a, b in _union(segments):
        if merged and merged[-1][1] + 1 == a:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return tuple(merged)


@dataclass(frozen=True)
class Scan:
    steps: int
    groups: tuple
    runs: tuple
    must: tuple
    before: tuple
    stats: dict

    def at(self, index):
        _require(type(index) is int and 0 <= index <= self.steps, "bad grid index")
        return tuple(any(a <= index <= b for a, b in ways) for ways in self.runs)

    def segments(self):
        """Yield inclusive grid endpoints, groups correct, and missing guards."""
        events = {0: [0, 0], self.steps + 1: [0, 0]}
        guard = sum(self.must)
        for item, protect in zip(self.runs, self.must, strict=True):
            for i, j in item:
                for at, delta in ((i, 1), (j + 1, -1)):
                    v = events.setdefault(at, [0, 0])
                    v[0] += delta
                    v[1] += delta * int(protect)
        a = 0
        good = covered = 0
        for point, (p, q) in sorted(events.items()):
            if point > a and (p or q or point > self.steps):
                yield a, point - 1, good, guard - covered
                a = point
            good += p
            covered += q

    def best(self):
        """Choose the widest protected maximum, then its lower midpoint."""
        best = max(
            ((ok, j - i, -i) for i, j, ok, lost in self.segments() if lost == 0), default=None
        )
        if best is None:
            return dict(status="blocked")
        count, width, start = best
        i = -start + width // 2
        right = self.at(i)
        _require(
            sum(right) == count and all(v or not keep for v, keep in zip(right, self.must)),
            "interval sweep disagrees with direct membership",
        )
        return dict(
            status="candidate",
            index=i,
            strength=i / self.steps,
            successes=count,
            span=(-start, -start + width),
            gained=[k for k, b, r in zip(self.groups, self.before, right) if r and not b],
            lost=[k for k, b, r in zip(self.groups, self.before, right) if b and not r],
        )


@dataclass(frozen=True)
class Line:
    base: torch.Tensor
    anchor: torch.Tensor
    step: torch.Tensor
    q: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self):
        _validate(self)

    @torch.no_grad()
    def relative(self, alpha):
        """Choice scores in starting units. The scale after zero is common within a row."""
        _require(type(alpha) in (int, float) and 0 <= alpha <= 1, "strength outside segment")
        q, g, h = self.q.unbind(1)
        r = (q + alpha * (2 * g + alpha * h)).sqrt()
        y = (self.anchor + alpha * self.step + self.base * r[:, None]) / self.scale[:, None]
        _require(finite(y), "score overflow")
        return y

    @torch.no_grad()
    def scan(
        self,
        accepted,
        *,
        group=None,
        required=None,
        margin=0.0,
        steps=4096,
        max_bytes=512 * 1024**2,
    ):
        """Recover all successful integer grid points t=i/steps.

        A positive margin is expressed in starting score units, NOT a
        constant logit margin after the final changing norm. At zero use
        first-index tie breaking. Supply every competing choice. The grid
        algorithm is numerical, not certified interval arithmetic. Test
        every selected point with the real model after storage. The maximum
        workspace covers major tensors, excluding Python lists of results.
        """
        _validate(self)
        _require(
            type(steps) is int and 1 <= steps <= 10**9 and type(max_bytes) is int and max_bytes > 0,
            "invalid grid or budget",
        )
        n, c = self.base.shape
        device = self.anchor.device
        _require(8 * n * (32 + 10 * c) <= max_bytes, "curve scan exceeds workspace")
        valid = _accept(accepted, self.anchor)
        total = int(valid.sum())
        _require(
            8 * (n * (48 + 10 * c) + total * (18 * c + 24)) <= max_bytes,
            "too many candidate comparisons",
        )
        _require(
            all(
                t is None
                or (
                    isinstance(t, torch.Tensor)
                    and t.device == device
                    and t.shape == (n,)
                    and t.dtype == kind
                )
                for t, kind in ((group, torch.long), (required, torch.bool))
            ),
            "invalid group or guards",
        )
        target = _expand(margin, n, self.base)
        _require(target.min() >= 0, "nonnegative margins only")
        r, i = valid.nonzero().T

        def contrast(t):
            return t[r, i, None] - t[r]

        a = contrast(self.anchor) - (target * self.scale)[r, None]
        b = contrast(self.step)
        v = contrast(self.base)
        q, g, h = self.q[r].unbind(1)
        at = torch.where(h > 0, (-g / h).clamp(0, 1), torch.zeros_like(h))
        low = (q + at * (2 * g + at * h)).sqrt()
        high = q.maximum(q + 2 * g + h).sqrt()
        small = v * low[:, None]
        big = v * high[:, None]
        # Outward slack avoids dropping a comparison near a bound.
        lower = a + b.clamp_max(0) + small.minimum(big)
        upper = a + b.clamp_min(0) + small.maximum(big)
        slack = 1.0e-10 * (a.abs() + b.abs() + big.abs() + 1.0)
        _require(all(finite(t) for t in (lower, upper, slack)), "unstable comparison bounds")
        bad = ~valid[r]
        impossible = ((upper < -slack) & bad).any(1)
        live = bad & (lower <= slack) & ~impossible[:, None]
        left, right = live.nonzero().T
        strict = (target[r[left]] == 0) & (i[left] > right)
        values = torch.stack(
            [a[left, right], b[left, right], v[left, right], q[left], g[left], h[left]], dim=1
        )
        sets = [() if off else ((0, steps),) for off in impossible.tolist()]
        for k, terms, tie in zip(left.tolist(), values.tolist(), strict.tolist(), strict=True):
            if sets[k]:
                sets[k] = _both(sets[k], _crossing(*terms, steps, tie))
        ids = list(range(n)) if group is None else group.tolist()
        passed = valid.gather(1, self.relative(0.0).argmax(1, keepdim=True)).flatten().tolist()
        protects = None if required is None else required.tolist()
        rows = [()] * n
        for key, options in zip(r.tolist(), sets):
            if options:
                rows[key] = _combine(rows[key] + options)
        result = {}
        used = {}
        old = {}
        for j, (key, prior) in enumerate(zip(ids, passed)):
            result[key] = _both(result[key], rows[j]) if key in result else rows[j]
            old[key] = old.get(key, True) and prior
            if protects is not None:
                used[key] = used.get(key, False) or protects[j]
        keys = tuple(sorted(result))
        stats = dict(
            rows=n,
            choices=c,
            accepted=total,
            tested=len(left),
            comparisons=int(bad.sum()),
            disjoint=sum(len(v) > 1 for v in result.values()),
        )
        return Scan(
            steps,
            keys,
            *(tuple(d[k] for k in keys) for d in (result, old if protects is None else used, old)),
            stats,
        )
