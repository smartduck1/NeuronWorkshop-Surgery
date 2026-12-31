"""Prove exact information loss on supplied activations, then compare new connections.

A deterministic downstream map using only a row of features must return
the same answer for identical rows. If different rows with the same
features admit no common answer, a better readout alone cannot fix all
of them. This finite-sample ceiling is optimistic. It assumes an arbitrary
deterministic map and says nothing about generalization, linearity or
training. Use only calibration cases to select extra connections.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite


def _keys(x, n, room):
    _require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and len(x) == n
        and x.dtype
        in (
            torch.bool,
            torch.int32,
            torch.long,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
        and not x.is_meta
        and x.layout == torch.strided
        and (not x.is_floating_point() or finite(x)),
        "expected aligned finite features",
    )
    _require(
        4 * x.element_size() * x.numel() + n * (96 + min(16, x.size(1)) * 64) <= room,
        "feature matrix over budget",
    )
    # Exact numeric identity. Signed zeros count as one value. No rounding,
    # approximated similarity search or digest collision is involved.
    y = x.detach().cpu().contiguous()
    # Early coordinate partitions avoid sorting a wide matrix if unique
    # activations can already be distinguished in the leading columns.
    group = torch.zeros(n, dtype=torch.long)
    for a in y.split(16, 1):
        active = group.bincount()[group] > 1
        if not active.any():
            break
        # Cases in a singleton partition remain singleton everywhere.
        dtype = torch.double if y.is_floating_point() else torch.long
        h = a[active].to(dtype)
        _, ids = torch.unique(
            torch.cat([group[active, None].to(dtype), h], 1), dim=0, return_inverse=True
        )
        group[active] = ids
        if not active.all():
            group[~active] = torch.arange(n - int(active.sum())) + int(ids.max()) + 1
    return group


def _join(a, b):
    # Stable grouping by two equivalence classes without concatenating
    # the original feature vectors. All indices are bounded by sample size.
    return torch.unique(a * len(b) + b, return_inverse=True)[1]


@dataclass(frozen=True)
class Ceiling:
    rows: int
    distinct: int
    achievable_at_most: int
    impossible: int
    collisions: list
    protected_possible: bool

    def report(self):
        return dict(
            rows=self.rows,
            distinct=self.distinct,
            achievable_at_most=self.achievable_at_most,
            impossible=self.impossible,
            collisions=self.collisions,
            protected_possible=self.protected_possible,
        )


class Aliases:
    """Rows with several valid answers are supported. No fitted weights."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, states, accepted, *, protect=None, max_bytes=512 * 1024**2):
        _require(
            isinstance(accepted, torch.Tensor)
            and accepted.dtype == torch.bool
            and accepted.ndim == 2
            and min(accepted.shape) > 0
            and accepted.any(1).all()
            and type(max_bytes) is int
            and max_bytes > 0,
            "need a nonempty set of acceptable answers per input",
        )
        n = len(accepted)
        _require(
            protect is None
            or (
                isinstance(protect, torch.Tensor)
                and protect.shape == (n,)
                and protect.dtype == torch.bool
                and not protect.is_meta
            ),
            "bad protected mask",
        )
        self._budget = max_bytes - accepted.numel() * 6 - 256 * n
        self.keys = _keys(states, n, self._budget)
        self.grades = accepted.cpu().clone()
        self.protected = (
            torch.zeros(n, dtype=torch.bool) if protect is None else protect.cpu().clone()
        )
        self._stamp = tuple(t._version for t in (self.keys, self.grades, self.protected))

    def _check(self):
        _require(
            self._stamp == tuple(t._version for t in (self.keys, self.grades, self.protected)),
            "changed design",
        )

    @torch.no_grad()
    def _count(self, group):
        n = len(group)
        count = group.bincount()
        # Only non-singletons can conflict. Check the actual intersection
        # of all accepted answer sets, not just pairwise intersections.
        duplicate = group[count[group] > 1].unique().tolist()
        rows = []
        total = n
        guard = True
        if duplicate:
            order = group.argsort(stable=True)
            start = count.cumsum(0) - count
            for k in duplicate:
                ix = order[start[k] : start[k] + count[k]]
                hit = self.grades[ix]
                if hit.all(0).any():
                    continue
                freq = hit.sum(0)
                best = int(freq.max())
                protected = self.protected[ix]
                valid = hit[protected].all(0)
                reachable = int(freq[valid].max()) if valid.any() else None
                if reachable is None:
                    guard = False
                total -= len(ix) - best
                rows.append(dict(ids=ix.tolist(), max_correct=best, with_protection=reachable))
        return Ceiling(n, int((count > 0).sum()), total, n - total, rows, guard)

    def measure(self, extra=None):
        self._check()
        key = self.keys
        if extra is not None:
            key = _join(key, _keys(extra, len(key), self._budget))
        return self._count(key)

    def choose(self, signals, *, max_sites=3, beam=8):
        """Approximate search for a joint disambiguating set.

        A pair may help when each input alone does nothing. Keep a beam
        of ties. Never interpret an unsuccessful finite search as proof
        that all other combinations are impossible.
        """
        self._check()
        _require(
            isinstance(signals, dict)
            and signals
            and all(type(k) is str and k.strip() for k in signals)
            and type(max_sites) is int
            and 0 < max_sites <= 20
            and type(beam) is int
            and beam > 0,
            "bad source search",
        )
        n = len(self.keys)
        remain = self._budget - 8 * n * (len(signals) + beam * (len(signals) + 2))
        parts = {k: _keys(v, n, remain) for k, v in sorted(signals.items())}

        def objective(r):
            return (not r.protected_possible, r.impossible)

        original = self.measure()
        best = original
        choice = ()
        layer = {(): self.keys}
        history = []
        for j in range(min(len(parts), max_sites)):
            if objective(best) == (False, 0):
                break
            candidates = {}
            for names, code in layer.items():
                for k, additional in parts.items():
                    if k in names:
                        continue
                    trial = tuple(sorted(names + (k,)))
                    if trial in candidates:
                        continue
                    new = _join(code, additional)
                    r = self._count(new)
                    candidates[trial] = ((objective(r), -r.distinct, trial), new)
                    history.append(
                        dict(
                            sites=list(trial),
                            impossible=r.impossible,
                            guard=r.protected_possible,
                            distinct=r.distinct,
                        )
                    )
                    if objective(r) < objective(best):
                        best = r
                        choice = trial
            if not candidates:
                break
            top = sorted(candidates, key=lambda t: candidates[t][0])[:beam]
            layer = {t: candidates[t][1] for t in top}
        return dict(
            before=original.report(), best=best.report(), sites=list(choice), considered=history
        )
