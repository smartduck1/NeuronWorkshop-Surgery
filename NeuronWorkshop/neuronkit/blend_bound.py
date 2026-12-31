"""Continuous search between two activation readers under additive shifts.

The worst gap on a weight segment is concave and piecewise linear. At
any mixture, a winning positive and a winning negative expose an affine
upper bound over the entire segment. Combine these bounds until the
largest possible gap nearly meets the best measured one. Keep separate
ordinary guards, which need no synthetic perturbation.

This is a linear calibration calculation in double precision. It does
not certify an unobserved transformer response. Recheck the selected
weights after storage conversion and insertion into the real network.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from .environments import _set
from .systems import finite
from .object_store import require


@dataclass(frozen=True)
class Sample:
    mix: float
    on: float
    off: float
    slope: float
    positive: tuple
    negative: tuple

    @property
    def gap(self):
        return self.on - self.off

    def bound(self, t):
        return self.gap + (t - self.mix) * self.slope


@dataclass(frozen=True)
class Optimum:
    sample: Sample
    ceiling: float
    checked: tuple
    resolved: bool

    def record(self):
        best = self.sample
        return dict(
            mixture=best.mix,
            separation=best.gap,
            ceiling=self.ceiling,
            queries=len(self.checked),
            resolved=self.resolved,
            positive=list(best.positive),
            negative=list(best.negative),
        )


def _line(z):
    a = np.asarray(z, dtype=np.float64)
    require(
        a.ndim == 2
        and a.shape[1] == 2
        and len(a) > 0
        and np.isfinite(a).all()
        and np.abs(a).max() <= 1.0e150,
        "need finite pair projections",
    )
    v = np.array([a[:, 0], a[:, 1] - a[:, 0]], order="C")
    v.setflags(write=False)
    return v


def _pair(table, mask):
    q = np.asarray(mask)
    require(
        q.dtype == np.bool_ and q.shape == (table.shape[1],) and q.any() and (~q).any(),
        "need both classes",
    )
    return tuple((np.ascontiguousarray(table[:, side]), np.flatnonzero(side)) for side in [q, ~q])


class Path:
    """Precompute endpoint scores for multiple searches or margin checks.

    Inputs are two columns per matrix, raw projections for the first
    and second direction. Raw factor rows are additive shifts. Pass a
    separate pair of unshifted guard scores and their Boolean labels if
    desired. A witness beginning with -1 means a guard row.
    """

    def __init__(self, scores, mask, effects, *, guard=None):
        require(
            type(effects) in (tuple, list) and 1 <= len(effects) <= 64, "expected additive factors"
        )
        self._classes = _pair(_line(scores), mask)
        self._parts = tuple(_line(z) for z in effects)
        if guard is not None:
            require(type(guard) in (tuple, list) and len(guard) == 2, "invalid guard specification")
            self._guard = _pair(_line(guard[0]), guard[1])
        else:
            self._guard = None

    @classmethod
    @torch.no_grad()
    def project(cls, x, y, factors, directions, *, guard=None, max_bytes=512 * 1024**2):
        rows, _, _ = _set(x, y, factors, max_bytes)
        require(
            isinstance(directions, torch.Tensor)
            and directions.shape == (2, x.size(1))
            and directions.is_floating_point()
            and directions.device == x.device
            and finite(directions),
            "need two compatible reader directions",
        )
        w = directions.detach().double().T
        g = None
        work = sum(t.numel() + 32 * len(t) for t in rows) + 8 * w.numel()
        if guard is not None:
            require(type(guard) in (tuple, list) and len(guard) == 2, "missing guard labels")
            u, b = guard
            require(
                isinstance(u, torch.Tensor)
                and u.device == x.device
                and u.ndim == 2
                and u.size(1) == x.size(1)
                and u.is_floating_point()
                and finite(u)
                and isinstance(b, torch.Tensor)
                and b.device == x.device
                and b.dtype == torch.bool
                and b.shape == (len(u),),
                "invalid clean stimuli",
            )
            work += u.numel() + 32 * len(u)
            require(8 * work <= max_bytes, "insufficient guard workspace")
            g = (u.detach().double() @ w, b)
        require(8 * work <= max_bytes, "insufficient projection workspace")
        return cls(rows[0] @ w, y, [v @ w for v in rows[1:]], guard=g)

    def at(self, t):
        """Return measured gap, limiting rows and a supporting slope."""
        require(type(t) in (int, float) and 0.0 <= t <= 1.0, "outside the segment")
        ends = []
        for (base, ids), pick in zip(self._classes, [np.argmin, np.argmax]):
            z = base[0] + t * base[1]
            row = pick(z)
            ends.append([float(z[row]), float(base[1, row]), [int(ids[row])]])
        for v in self._parts:
            z = v[0] + t * v[1]
            for side, j in enumerate((z.argmin(), z.argmax())):
                ends[side][0] += float(z[j])
                ends[side][1] += float(v[1, j])
                ends[side][2].append(int(j))
        if self._guard is not None:
            for side, ((base, ids), pick) in enumerate(zip(self._guard, [np.argmin, np.argmax])):
                z = base[0] + t * base[1]
                j = pick(z)
                if z[j] > ends[side][0] if side else z[j] < ends[side][0]:
                    ends[side] = [float(z[j]), float(base[1, j]), [-1, int(ids[j])]]
        pos, neg = ends
        return Sample(float(t), pos[0], neg[0], pos[1] - neg[1], tuple(pos[2]), tuple(neg[2]))

    def maximize(self, *, tolerance=1.0e-10, rounds=64):
        """Absolute numerical tolerance, no interval arithmetic or monotonicity assumption."""
        require(
            type(tolerance) in (int, float)
            and math.isfinite(tolerance)
            and tolerance >= 0.0
            and type(rounds) is int
            and 2 <= rounds <= 10000,
            "invalid optimization parameters",
        )
        a, b = self.at(0.0), self.at(1.0)
        log = [a, b]
        best = max(log, key=lambda e: e.gap)
        if a.slope <= 0.0 or b.slope >= 0.0:
            return Optimum(best, best.gap, tuple(log), True)
        ceiling = math.inf
        for _ in range(rounds - 1):
            root = a.mix + (b.bound(a.mix) - a.gap) / (a.slope - b.slope)
            t = max(a.mix, min(root, b.mix))
            top = max(a.bound(t), b.bound(t)) if root != t else min(a.bound(t), b.bound(t))
            # If cancellation pushes the intersection outside the
            # bracket, retain a conservative endpoint bound instead.
            if root != t:
                top = min(a.bound(b.mix), b.bound(a.mix))
            ceiling = max(best.gap, min(ceiling, top))
            if ceiling - best.gap <= tolerance or len(log) >= rounds:
                break
            if not a.mix < t < b.mix:
                t = (a.mix + b.mix) * 0.5
            if not a.mix < t < b.mix:
                break
            q = self.at(t)
            log.append(q)
            if q.gap > best.gap:
                best = q
            if q.slope == 0.0:
                ceiling = best.gap
                break
            if q.slope > 0.0:
                a = q
            else:
                b = q
        return Optimum(best, max(best.gap, ceiling), tuple(log), ceiling - best.gap <= tolerance)

    def range(self, floor, *, tolerance=1.0e-8, rounds=64):
        """Find the widest passing interval, giving inner and outer endpoints.

        Uses concavity. No extrapolation. If feasibility is unresolved,
        no passing range is supplied. Re-evaluate endpoints in storage.
        """
        require(
            type(floor) in (int, float)
            and math.isfinite(floor)
            and type(tolerance) in (int, float)
            and 0.0 < tolerance < 1.0,
            "invalid requested floor or resolution",
        )
        top = self.maximize(tolerance=0.0, rounds=rounds)
        if top.ceiling < floor:
            return dict(status="empty", optimum=top.record())
        if top.sample.gap < floor:
            return dict(status="unresolved", optimum=top.record())
        inner = []
        outer = []
        for side in (0.0, 1.0):
            stop = side
            go = top.sample.mix
            if self.at(side).gap >= floor:
                go = stop
            for _ in range(rounds):
                if abs(stop - go) <= tolerance:
                    break
                j = (stop + go) * 0.5
                if self.at(j).gap >= floor:
                    go = j
                else:
                    stop = j
            inner.append(go)
            outer.append(stop)
        done = max(abs(a - b) for a, b in zip(inner, outer)) <= tolerance
        return dict(
            status="bounded" if done else "partial", inner=inner, outer=outer, optimum=top.record()
        )
