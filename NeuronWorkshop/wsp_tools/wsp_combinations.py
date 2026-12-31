"""Use complete, repeated ablation results to diagnose and order weight changes.

Cases are bit sets. No assumption of monotone effects. The model owner
must verify every mask came from the same parent with the indicated
coefficients. Keep test outcomes out of candidate selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, fsum

from .wsp_panels import Panel, Frame, Guard, _union, need


def _plan(names, budget):
    if "." in (__package__ or ""):
        from ..neuronkit.coalition import design
    else:
        from neuronkit.coalition import design
    return design(names, budget=budget, exhaustive=True)


def _smaller(row):
    """OR over all proper submasks. Includes non-adjacent effects."""
    below = [0] * len(row)
    for k in range(1, len(row)):
        remaining = k
        result = 0
        while remaining:
            low = remaining & -remaining
            i = k ^ low
            result |= row[i] | below[i]
            remaining ^= low
        below[k] = result
    return below


@dataclass(frozen=True, slots=True)
class Minimal:
    names: tuple
    panel: Panel
    confirmed: tuple
    possible: tuple
    target: str
    removed: bool

    def cases(self, mask):
        need(type(mask) is int and 0 <= mask < len(self.confirmed), "bad combination")
        return dict(
            confirmed=self.panel.names(self.confirmed[mask]),
            pending=self.panel.names(self.possible[mask] & ~self.confirmed[mask]),
        )

    def for_case(self, name):
        """All inclusion-minimal sets, with uncertain evidence separate."""
        bit = 1 << self.panel.cases.index(name)

        def groups(masks):
            return [
                [key for j, key in enumerate(self.names) if i & (1 << j)]
                for i, t in enumerate(masks)
                if t & bit
            ]

        pending = [v & ~t for v, t in zip(self.possible, self.confirmed, strict=True)]
        return dict(
            confirmed=groups(self.confirmed),
            pending=groups(pending),
            target=self.target,
            removed=self.removed,
        )


class Combinations:
    """An exhaustive cube of Frame grades, indexed by which edits are installed.

    Mask zero is the baseline. Bit i means names[i] is installed. Measure
    every mask using identical cases, runs, grading and host configuration.
    Frame.unknown can record missing outcomes within an experiment. Any
    missing grade at a proposed step blocks that step.
    """

    def __init__(self, names, frames, *references, budget=4096, max_bytes=512 * 1024**2):
        self.plan = _plan(names, budget)
        need(
            type(frames) is dict
            and all(type(i) is int for i in frames)
            and set(frames) == set(self.plan.masks),
            "measure every combination",
        )
        rows = tuple(frames[k] for k in self.plan.masks)
        need(
            all(
                isinstance(t, Frame) and (t.panel is rows[0].panel or t.panel == rows[0].panel)
                for t in rows
            ),
            "incompatible grade panels",
        )
        p = rows[0].panel
        need(
            type(max_bytes) is int and len(rows) * (36 * (64 + 2 * p.size) + 240) <= max_bytes,
            "combination table over budget",
        )
        self.panel = p
        self.frames = rows
        self.guard = Guard(rows[0], *references)
        self.stable = tuple(t.common() for t in rows)
        self.any = tuple(_union(t.hits) for t in rows)
        self.unknown = tuple(_union(t.unknown) for t in rows)
        self.certain = p.full ^ _union(self.unknown)

    def minimal(self, *, target="pass", removed=False):
        """All minimal ways to get the target *on every run* for each case.

        With removed=True start from the fully edited model and measure
        sets to remove. A confirmed minimum holds even if the unknown
        grades are adversarial. A possible minimum holds for at least one
        assignment of the missing grades. The empty set may be minimal.
        """
        need(target in ("pass", "fail") and type(removed) is bool, "bad target")
        full = self.panel.full
        sure = (
            self.stable
            if target == "pass"
            else tuple(full ^ (a | b) for a, b in zip(self.any, self.unknown, strict=True))
        )
        if not _union(self.unknown):
            maybe = sure
        elif target == "pass":

            def compatible(t):
                v = full
                for h, u in zip(t.hits, t.unknown, strict=True):
                    v &= h | u
                return v

            maybe = tuple(compatible(t) for t in self.frames)
        else:
            maybe = tuple(full ^ a for a in self.any)
        if removed:
            same = sure is maybe
            sure = sure[::-1]
            maybe = sure if same else maybe[::-1]

        def only(values, strict):
            return tuple(x & ~y for x, y in zip(values, _smaller(strict), strict=True))

        yes = only(sure, maybe)
        pending = yes if sure is maybe else only(maybe, sure)
        return Minimal(self.plan.names, self.panel, yes, pending, target, removed)

    def effects(self):
        """Exact Shapley values of total all-run successes on complete cases.

        For each edit include how many outcomes it can both fix and break
        under different backgrounds. A positive average can hide damage.
        """
        d = len(self.plan.names)
        eligible = self.certain
        value = [m & eligible for m in self.stable]
        weights = [1 / (d * comb(d - 1, s)) for s in range(d)]
        rows = []
        for j, name in enumerate(self.plan.names):
            bit = 1 << j
            added = lost = 0
            plus = []
            minus = []
            for m in self.plan.masks:
                if m & bit:
                    continue
                a, b = value[m], value[m | bit]
                gain = b & ~a
                harm = a & ~b
                added |= gain
                lost |= harm
                w = weights[m.bit_count()]
                plus.append(gain.bit_count() * w)
                minus.append(harm.bit_count() * w)
            pos, neg = fsum(plus), fsum(minus)
            rows.append(
                dict(
                    name=name,
                    gains=pos,
                    losses=neg,
                    value=pos - neg,
                    ever_fixed=added.bit_count(),
                    ever_broken=lost.bit_count(),
                    both=(added & lost).bit_count(),
                )
            )
        delta = value[-1].bit_count() - value[0].bit_count()
        return dict(
            complete=eligible.bit_count(),
            total=len(self.panel.cases),
            delta=delta,
            error=abs(fsum(t["value"] for t in rows) - delta),
            effects=rows,
        )

    def sequence(self, *, together=1, limit=2**21, goal=None):
        """Find an additive edit order with no losses at any measured step.

        Every past win, even on just one run, must pass ALL runs forever
        after. Root uncertainty blocks every proposal. Only explicit joint
        steps of at most together groups are allowed. Maximize the final
        count of stable successes, prefer fewer changed groups, then the
        least simultaneous additions. A named goal fixes the final mask.
        A blocked goal never substitutes another or weakens a guard.
        """
        d = len(self.plan.names)
        n = len(self.frames)
        need(
            type(together) is int
            and 1 <= together <= d
            and type(limit) is int
            and limit > 0
            and (goal is None or (type(goal) is int and 0 < goal < n)),
            "bad step or goal",
        )
        cost = sum(comb(d, k) * (1 << (d - k)) for k in range(1, together + 1))
        need(cost <= limit, "too many possible jumps, reduce together or group count")
        eligible = [self.guard.screen(t).clear for t in self.frames]
        path = {0: (0, 0, 0)}
        visited = 0
        for m in range(1, n):
            if not eligible[m] or (goal is not None and m & ~goal):
                continue
            bits = [1 << i for i in range(d) if m & (1 << i)]
            pick = None
            for size in range(1, min(together, len(bits)) + 1):
                for which in combinations(bits, size):
                    visited += 1
                    source = m ^ sum(which)
                    if source not in path or self.any[source] & ~self.stable[m]:
                        continue
                    peak, prior, _ = path[source]
                    key = (max(peak, size), prior + (size - 1) ** 2, source)
                    if pick is None or key < pick:
                        pick = key
            if pick is not None:
                path[m] = pick
        reachable = [k for k in path if k and (goal is None or k == goal)]
        meta = dict(
            together=together,
            checked=visited,
            safe_final=sum(eligible[1:]),
            reachable=len(path) - 1,
            goal=goal,
            total=n - 1,
            required=self.guard.required.bit_count(),
            pending=self.guard.pending.bit_count(),
            replay_required=True,
        )
        if not reachable:
            return dict(meta, status="blocked", steps=[], selected=None)

        def rank(i):
            peak, penalty, _ = path[i]
            return (-self.stable[i].bit_count(), i.bit_count(), peak, penalty, i)

        chosen = min(reachable, key=rank)
        m = chosen
        chain = []
        while m:
            parent = path[m][2]
            trial = self.guard.screen(self.frames[m])
            need(trial.clear and not (self.any[parent] & ~self.stable[m]), "unsafe transition")
            chain.append(
                dict(mask=m, parent=parent, add=self.plan.members(m ^ parent), **trial.counts())
            )
            m = parent
        return dict(
            meta,
            status="candidate",
            selected=chosen,
            steps=list(reversed(chain)),
            summary=self.guard.explain(self.frames[chosen]),
        )
