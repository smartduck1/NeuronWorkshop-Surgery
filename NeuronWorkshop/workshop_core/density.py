"""Compare stored weights across layers, components and checkpoints on CPU.

Rows here mean slices on axis 0 for matrices and higher ranks. A scalar or
a vector occupies one row. Occupancy and energy concentration describe
storage. To measure a path's role in prediction, also run a causal probe
and a graded panel. No architecture-specific names are required.
"""

from __future__ import annotations

import copy
import math
import re
from collections import OrderedDict
from collections.abc import Mapping
from itertools import chain

import numpy as np

from .common import WorkshopError, as_int, hashfile, name_ok, require
from .progress import measure
from .streaming import section


class _Energy:
    """Keep scaled second and fourth moments without squaring huge weights."""

    def __init__(self):
        self.high = self.s2 = self.s4 = 0.0

    def update(self, values):
        x = np.abs(values.astype(np.float64, copy=False))
        peak = float(x.max())
        require(math.isfinite(peak), "Invalid weight magnitude")
        if peak == 0:
            return
        with np.errstate(under="ignore"):
            if peak > self.high:
                ratio2 = (self.high / peak) ** 2
                self.s2 *= ratio2
                self.s4 *= ratio2 * ratio2
                self.high = peak
            x /= self.high
            x *= x
            self.s2 += float(x.sum())
            x *= x
            self.s4 += float(x.sum())

    def result(self, n):
        return dict(
            peak=self.high,
            rms=self.high * math.sqrt(min(1.0, self.s2 / n)),
            energy_support=min(1.0, self.s2**2 / (n * self.s4)) if self.s4 else 0.0,
        )


class _Rows:
    """Reduce first-axis activity across arbitrary physical block boundaries."""

    def __init__(self, width):
        self.width = width
        self.first = self.filled = 0
        self.carry = np.zeros(3, dtype=bool)
        self.total = np.zeros(5, dtype=np.int64)
        self.details = [[] for _ in range(3)]

    def _consume(self, old, new, changed):
        lost = old & ~new
        added = new & ~old
        for i, flags in enumerate((old, new, changed, lost, added)):
            self.total[i] += np.count_nonzero(flags)
            if i >= 2 and len(self.details[i - 2]) < 8:
                ids = self.details[i - 2]
                ids.extend(
                    (np.flatnonzero(flags)[: 8 - len(ids)] + self.first).tolist()
                )
        self.first += len(old)

    def update(self, *parts):
        left = 0
        size = len(parts[0])
        if self.filled:
            left = min(size, self.width - self.filled)
            self.carry |= [np.any(x[:left]) for x in parts]
            self.filled += left
            if self.filled == self.width:
                self._consume(*self.carry[:, None])
                self.filled = 0
                self.carry[:] = False
        stop = size - (size - left) % self.width
        if stop > left:
            self._consume(
                *(x[left:stop].reshape(-1, self.width).any(axis=1) for x in parts)
            )
        if stop < size:
            self.carry[:] = [np.any(x[stop:]) for x in parts]
            self.filled = size - stop


def _family(name):
    # An optional grouping label never determines which tensors get measured.
    m = re.search(r"(?:^|[./:\[])(?:-?\d+)(?=[./:\]]|$)", name)
    if m:
        return name[: m.end() + int(name[m.end() :].startswith("]"))]
    parent, sep, _ = name.replace("/", ".").rpartition(".")
    return parent if sep and parent else name


def _parts(view, name):
    return tuple((k, i, r["xor"]) for k, i, r in view.by_name.get(name, ()))


def _measure(slot, old, new, common, advance):
    name = slot.name
    total = math.prod(slot.shape)
    height = slot.shape[0] if len(slot.shape) > 1 else 1
    width = total // height
    pairs = (
        ((x, x) for x in new.blocks(name))
        if common
        else zip(old.blocks(name), new.blocks(name), strict=True)
    )
    pos = 0
    rows = _Rows(width)
    a = _Energy()
    b = a if common else _Energy()
    before = after = changed = erased = added = flipped = 0
    for left, right in pairs:
        require(len(left) == len(right), "Storage alignment changed")
        tile = section(slot, len(left), pos)
        u = tile.decode(left).reshape(-1)
        v = u if common else tile.decode(right).reshape(-1)
        a.update(u)
        original = u != 0
        active = original
        before += int(np.count_nonzero(original))
        if common:
            different = np.broadcast_to(False, u.shape)
            after = before
        else:
            b.update(v)
            active = v != 0
            after += int(np.count_nonzero(active))
            different = u != v
            changed += int(np.count_nonzero(different))
            erased += int(np.count_nonzero(original & ~active))
            added += int(np.count_nonzero(~original & active))
            flipped += int(
                np.count_nonzero(original & active & (np.signbit(u) != np.signbit(v)))
            )
        rows.update(original, active, different)
        pos += u.size
        advance(len(left))
    require(
        pos == total and rows.first == height and not rows.filled,
        "Incomplete layer read",
    )
    require(before + added == after + erased, "Inconsistent density transition")
    axis0, axis1, delta, off, on = map(int, rows.total)
    return dict(
        name=name,
        storage=slot.kind,
        shape=list(slot.shape),
        bytes=slot.size,
        elements=total,
        rows=height,
        before=dict(
            nonzero=before,
            density=before / total,
            occupied_rows=axis0,
            **a.result(total),
        ),
        after=dict(
            nonzero=after, density=after / total, occupied_rows=axis1, **b.result(total)
        ),
        changed=changed,
        became_zero=erased,
        became_nonzero=added,
        reversed_sign=flipped,
        changed_rows=delta,
        lost_rows=off,
        gained_rows=on,
        first_changed=rows.details[0],
        first_lost=rows.details[1],
        first_gained=rows.details[2],
    )


def summarize(entries):
    """Return element-weighted totals. Empty selections have unknown density."""
    entries = list(entries)
    keys = (
        "bytes",
        "elements",
        "rows",
        "changed",
        "became_zero",
        "became_nonzero",
        "reversed_sign",
        "changed_rows",
        "lost_rows",
        "gained_rows",
    )
    totals = {k: sum(r[k] for r in entries) for k in keys}
    totals["tensors"] = len(entries)
    for state in ("before", "after"):
        active = sum(r[state]["nonzero"] for r in entries)
        totals[state] = dict(
            nonzero=active,
            occupied_rows=sum(r[state]["occupied_rows"] for r in entries),
            density=active / totals["elements"] if totals["elements"] else None,
        )
    return totals


class LayerAtlas:
    """Reuse measurements of identical, verified tensor histories in this process.

    Keys include the complete model identity and both ordered edit histories
    for one tensor. Cache hits recheck the associated patch payloads. Every
    scan checks the base before and after reading. The cache holds counts
    and statistics only. Its contents are never accepted for a bake.
    """

    def __init__(self, capacity=32768):
        self.capacity = as_int(capacity, "number of entries", 0, 1000000)
        self._cache = OrderedDict()

    def clear(self):
        """Drop every in-memory measurement without changing a project."""
        self._cache.clear()

    def scan(self, project, revision="base", *, against="base", match="", groups=None):
        """Compare a revision with an ancestor or sibling and report every selected tensor."""
        return self.series(
            project, [revision], against=against, match=match, groups=groups
        )[0]

    def series(self, project, revisions, *, against="base", match="", groups=None):
        """Share base verification and unchanged work across a sequence of checkpoints.

        A groups mapping overrides inferred display labels by exact tensor name.
        A match is a literal substring. Locked storage is listed separately.
        """
        require(
            type(revisions) in (list, tuple) and 1 <= len(revisions) <= 4096,
            "Provide one or more revisions",
        )
        require(type(match) is str, "Choose a literal name filter")
        groups = {} if groups is None else groups
        require(
            isinstance(groups, Mapping) and set(groups) <= project.model.slots.keys(),
            "Group map must use exact weight names",
        )
        labels = {k: name_ok(v, "group name") for k, v in groups.items()}
        for name in [against, *revisions]:
            name_ok(name, "revision")
        selected = []
        skipped = []
        for name, slot in project.model.slots.items():
            if match not in name:
                continue
            if slot.editable:
                selected.append(slot)
            else:
                skipped.append(
                    dict(name=name, reason=slot.locked or slot.kind, bytes=slot.size)
                )
        require(selected or skipped, "No tensors match that name filter")
        project.verify_base()
        first = project.overlay(against)
        pending = OrderedDict()
        results = []
        for ident in revisions:
            last = project.overlay(ident)
            todo = []
            for slot in selected:
                name = slot.name
                prev = _parts(first, name)
                curr = _parts(last, name)
                key = (project.base_id, name, prev, curr)
                todo.append((slot, key, pending.get(key, self._cache.get(key))))
            count = sum(slot.size for slot, key, cached in todo if cached is None)
            measured = 0
            weights = []
            bad = []
            with measure("Mapping stored connections", count) as advance:
                for slot, key, row in todo:
                    name = slot.name
                    if row is not None:
                        for k, i, target in set(chain(key[-2], key[-1])):
                            require(
                                hashfile(project.ledger.payload(k, i)) == target,
                                "A stored edit changed after the earlier measurement",
                            )
                    else:
                        try:
                            row = _measure(
                                slot, first, last, key[-2] == key[-1], advance
                            )
                        except WorkshopError as exc:
                            # Only recognize a decoder's specific nonfinite input diagnostic.
                            # Corrupt history, truncated data and unrelated failures must stop the scan.
                            if (
                                str(exc) != f"Nonfinite data in {name}"
                                or key[-1]
                                or key[-2]
                            ):
                                raise
                            bad.append(
                                dict(name=name, storage=slot.kind, reason=str(exc))
                            )
                            continue
                        measured += slot.size
                    if self.capacity:
                        pending[key] = row
                        pending.move_to_end(key)
                        if len(pending) > self.capacity:
                            pending.popitem(last=False)
                    weights.append(
                        dict(copy.deepcopy(row), group=labels.get(name, _family(name)))
                    )
            by_group = {}
            for row in weights:
                by_group.setdefault(row["group"], []).append(row)
            totals = summarize(weights)
            results.append(
                dict(
                    type="workshop.density.v1",
                    base=project.base_id,
                    revision=ident,
                    against=against,
                    match=match,
                    weights=weights,
                    skipped=copy.deepcopy(skipped),
                    invalid=bad,
                    totals=totals,
                    groups=[
                        dict(group=name, **summarize(items))
                        for name, items in by_group.items()
                    ],
                    measured_bytes=measured,
                    reused_bytes=totals["bytes"] - measured,
                )
            )
        project.verify_base()
        self._cache.update(pending)
        for key in pending:
            self._cache.move_to_end(key)
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return results


def scan(project, revision="base", **options):
    """Measure stored values once. Retain a LayerAtlas for repeated comparisons."""
    return LayerAtlas(0).scan(project, revision, **options)
