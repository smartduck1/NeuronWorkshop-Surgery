"""Read-only, branch-specific index of individual weight histories.

One hash-checked read of each needed object per pass. Stores scalar values
locally. A trace links evidence to edits between observations. It does
not establish that any listed coordinate caused a regression.
"""

from __future__ import annotations
import collections
from dataclasses import dataclass
import math
from types import MappingProxyType
import torch
from .object_store import require, token


@dataclass(frozen=True, slots=True)
class Event:
    revision: str
    label: str
    policy: str


@dataclass(frozen=True, slots=True)
class HistoryIndex:
    root: str
    revision: str
    edited: tuple
    sizes: object
    _points: object
    _coordinates: object
    _steps: object
    audited: bool
    total: int

    @classmethod
    @torch.no_grad()
    def build(cls, ledger, *, revision=None, names=None, max_events=1_000_000, audit=True):
        """Freeze the state at revision. Earlier snapshots never silently follow HEAD.

        audit=True additionally re-hashes the entire live base. In both modes
        each selected object is hash-checked, stored weights are checked for
        continuity and historical branches start at the same selected bytes.
        The limit applies to decoded events across both involved histories
        excluding shared revisions. A ledger's per-object limits still apply.
        """
        from .ledger import Cells, _bound, _same

        require(
            type(audit) is bool and type(max_events) is int and max_events > 0,
            "bad audit or event limit",
        )
        with ledger._use(publish=True):
            target = ledger.head_id if revision is None else token(revision)
            if audit:
                ledger._verify(ledger.head_id)
            path = ledger._path(target)
            live = path if target == ledger.head_id else ledger._path(ledger.head_id)
            if names is not None:
                require(not isinstance(names, (str, bytes)), "pass names as a collection")
                names = tuple(names)
                require(
                    names
                    and all(type(s) is str and s for s in names)
                    and len(names) == len(set(names)),
                    "invalid or repeated names",
                )
            else:
                names = sorted({k for _, r in path for k in r["parts"]})
            sizes = {}
            points = {}
            stored = 0
            count = 0
            steps = [Event(ledger.root_id, "origin", "base")]
            coords = [[]]
            for rev, node in path:
                steps.append(Event(rev, node["label"], node["policy"]))
                coords.append([])
            for k in names:
                t = _bound(ledger.model, k)
                sizes[k] = t.numel()
                lookup = {}

                def read(branch):
                    nonlocal stored
                    seq = []
                    for level, (key, n) in enumerate(branch, 1):
                        if k not in n["parts"]:
                            continue
                        if key not in lookup:
                            data = ledger.store.read(n["parts"][k])
                            d = Cells.unpack(data, t, ledger.store.limit)
                            stored += len(d.index)
                            require(
                                stored <= max_events, "event limit exceeded, select fewer names"
                            )
                            lookup[key] = d
                        seq.append((level, lookup[key]))
                    return seq

                a = read(path)
                b = a if live is path else read(live)
                hits = collections.defaultdict(list)
                if lookup:
                    keys = torch.cat([d.index for d in lookup.values()]).unique(sorted=True)
                    state = t.view(-1).index_select(0, keys.to(t.device)).cpu()
                    # Work on a sparse private copy. Never touch a live tensor.
                    for _, d in reversed(b):
                        q = torch.searchsorted(keys, d.index)
                        require(
                            _same(state[q], d.after), "current bytes or parent history do not match"
                        )
                        state[q] = d.before
                    for level, d in a:
                        q = torch.searchsorted(keys, d.index)
                        require(
                            _same(state[q], d.before),
                            "discontinuous or incompatible historical patch",
                        )
                        state[q] = d.after
                        count += len(d.index)
                        for i, u, v in zip(
                            d.index.tolist(), d.before.tolist(), d.after.tolist(), strict=True
                        ):
                            hits[i].append((level, u, v))
                            coords[level].append((k, i))
                points[k] = MappingProxyType({i: tuple(events) for i, events in hits.items()})
            offsets = MappingProxyType({ev.revision: i for i, ev in enumerate(steps)})
            require(ledger.store.head() == ledger.head_id, "stale branch head")
            return cls(
                ledger.root_id,
                target,
                tuple(steps),
                MappingProxyType(sizes),
                MappingProxyType(points),
                tuple(tuple(s) for s in coords),
                offsets,
                audit,
                count,
            )

    def _point(self, name, i):
        require(
            type(name) is str
            and name in self.sizes
            and type(i) is int
            and 0 <= i < self.sizes[name],
            "unknown parameter or invalid flat coordinate",
        )
        return self._points[name].get(i, ())

    def trace(self, name, index):
        rows = self._point(name, index)
        return [
            dict(
                revision=self.edited[n].revision,
                label=self.edited[n].label,
                before=a,
                after=b,
                policy=self.edited[n].policy,
            )
            for n, a, b in rows
        ]

    def trace_many(self, name, indices):
        """Return trails in input order, including repeated or untouched lookups."""
        if isinstance(indices, torch.Tensor):
            require(
                indices.ndim == 1 and indices.dtype in (torch.int64, torch.int32),
                "invalid index vector",
            )
            indices = indices.tolist()
        return [self.trace(name, i) for i in indices]

    def between(self, after, through):
        """List every selected write, including reversals, in (after, through]."""
        require(
            after in self._steps
            and through in self._steps
            and self._steps[after] <= self._steps[through],
            "missing or out-of-order revision",
        )
        return [
            dict(
                revision=self.edited[i].revision,
                label=self.edited[i].label,
                policy=self.edited[i].policy,
                cells=list(self._coordinates[i]),
            )
            for i in range(self._steps[after] + 1, self._steps[through] + 1)
        ]

    def narrow(self, loss):
        """Accept a chain-trace last_good / first_observed_bad record."""
        require(
            isinstance(loss, dict) and "last_good" in loss and "first_observed_bad" in loss,
            "provide an observed loss record",
        )
        window = self.between(loss["last_good"], loss["first_observed_bad"])
        require(bool(window), "empty loss interval")
        return dict(
            adjacent=len(window) == 1,
            window=window,
            counts=[len(v["cells"]) for v in window],
            revision=self.revision,
            parameters=sorted(self.sizes),
        )

    def reversals(self, name):
        """Find coordinates returned to the same boundary value, including signed zero."""
        require(name in self._points, "unindexed parameter")
        return sorted(
            i
            for i, events in self._points[name].items()
            if len(events) > 1
            and events[0][1] == events[-1][2]
            and math.copysign(1.0, events[0][1]) == math.copysign(1.0, events[-1][2])
        )
