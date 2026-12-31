"""Project whole sparse directions through the physical writer before a forward pass.

Use forecast(source, plan) on an open model or project. The direction describes
joint edits, not independent tests. Repeated strengths that produce the same
numeric coordinates share an outcome ID. Work across a shared quantization block
is evaluated together on the parent's actual bytes. Read-only, local preview.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .common import WorkshopError, as_int, keys, name_ok, number, require
from .model import FLOATS, KINDS, QUANT, Model
from .streaming import geometry, section
from .window import _linear, _physical, _resolve


def _direct(slot, values):
    """Match the accumulator precision and the scalar set writer."""
    if slot.kind == "F64":
        return values
    data = values.astype("<f4")
    if slot.kind == "BF16":
        u = data.view("<u4")
        u = (u + np.uint32(32767) + ((u >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return u.view("<f4").astype("f8")
    return data.astype(KINDS[slot.kind]).astype("f8")


def _joint(local, raw, positions, desired):
    """Vectorize independent copies of one physical block with the production codec."""
    first = local.decode(raw).ravel()
    unit, width = geometry(local)
    require(len(first) == unit and width == len(raw), "Unaligned physical block")
    answer = np.empty_like(desired, dtype="f8")
    for start in range(0, len(desired), 256):
        interval = slice(start, start + 256)
        proposals = desired[interval]
        n = len(proposals)
        block = replace(local, shape=(n, unit), size=n * width)
        values = np.broadcast_to(first, (n, unit)).astype("<f4", copy=True)
        values[:, positions] = proposals
        saved = block.encode(values, raw * n, protect=True)
        readback = block.decode(saved)
        require(
            not np.any((values == first) & (readback != first)),
            "Unexpected collateral changes",
        )
        answer[interval] = readback[:, positions]
    return answer


def _key(values):
    # Numerical equivalence, including positive and negative zero.
    v = np.asarray(values, dtype="<f8").copy()
    v[v == 0] = 0
    return hashlib.sha256(v.tobytes()).digest()


@dataclass
class Forecast:
    """Rows correspond to strengths, columns to input coordinates in the same order."""

    names: list
    indices: list
    kinds: list
    scales: np.ndarray
    before: np.ndarray
    desired: np.ndarray
    stored: np.ndarray
    errors: dict
    joint: int
    shared: int

    def groups(self):
        """Group viable candidates by effective direction, marking unchanged rows -1."""
        found = {_key(self.before): -1}
        result = []
        for i, values in enumerate(self.stored):
            if i in self.errors:
                result.append(None)
            else:
                result.append(found.setdefault(_key(values), i))
        return result

    def edits(self, i):
        """Request the original targets, preserving the shared code decision and rounding limits."""
        as_int(i, "candidate", 0, len(self.scales) - 1)
        require(i not in self.errors, "Rejected strength")
        changed = {self.names[j] for j in np.flatnonzero(self.stored[i] != self.before)}
        require(changed, "No numerical change survived")
        # An erased value can still constrain a shared block's optimum. Keep
        # these targets when any coordinate on the same tensor survived.
        return [
            {
                "op": "set",
                "target": name,
                "slice": list(self.indices[j]),
                "value": float(self.desired[i, j]),
            }
            for j, name in enumerate(self.names)
            if name in changed and self.before[j] != self.desired[i, j]
        ]

    def summary(self, *, detail=4096):
        """Give the first distinct strengths and exact numeric outcomes, within an output budget."""
        budget = as_int(detail, "report cells", 0, 131072)
        codes = self.groups()
        by_column = []
        viable = np.array([i not in self.errors for i in range(len(codes))])
        for j, name in enumerate(self.names):
            levels = self.stored[viable, j]
            moved = np.flatnonzero(viable & (self.stored[:, j] != self.before[j]))
            closest = (
                min(moved, key=lambda i: abs(self.scales[i])) if len(moved) else None
            )
            by_column.append(
                {
                    "target": name,
                    "index": list(self.indices[j]),
                    "storage": self.kinds[j],
                    "before": float(self.before[j]),
                    "levels": len(np.unique(levels)),
                    "changed": len(moved),
                    "smallest_tested_move": None
                    if closest is None
                    else float(self.scales[closest]),
                }
            )
        rows = []
        for i, scale in enumerate(self.scales):
            row = {
                "index": i,
                "strength": float(scale),
                "valid": i not in self.errors,
                "representative": codes[i],
            }
            if i in self.errors:
                row.update(reason=self.errors[i])
            else:
                changed = self.stored[i] != self.before
                erased = (self.desired[i] != self.before) & ~changed
                error = np.abs(self.desired[i] - self.stored[i])
                require(np.isfinite(error).all(), "Reduce the requested magnitude")
                row.update(
                    changed=int(changed.sum()),
                    erased=int(erased.sum()),
                    max_error=float(error.max()),
                )
                if budget >= len(changed):
                    row.update(
                        requested=self.desired[i].tolist(),
                        stored=self.stored[i].tolist(),
                    )
                    budget -= len(changed)
            rows.append(row)
        distinct = sum(id_ == i for i, id_ in enumerate(codes))
        return {
            "type": "workshop.storage-forecast.v1",
            "columns": by_column,
            "rows": rows,
            "requested": len(rows),
            "rejected": len(self.errors),
            "distinct": distinct,
            "unchanged": codes.count(-1),
            "duplicates": len(rows) - len(self.errors) - distinct - codes.count(-1),
            "joint_blocks": self.joint,
            "shared_blocks": self.shared,
            "collateral_limit": 0,
            "note": "Read-only storage preview. Distinct counts changed numerical outcomes, with unchanged coordinates protected. Test model quality separately.",
        }


def _project_grid(fn, fallback, errors):
    """A single out-of-range strength must not hide legal alternatives."""
    out = np.broadcast_to(fallback, (len(errors["invalid"]), len(fallback))).astype(
        "f8", copy=True
    )

    def fill(start, stop):
        try:
            x = fn(slice(start, stop))
            require(
                x.shape == (stop - start, len(fallback)) and np.isfinite(x).all(),
                "Nonfinite quantized proposal",
            )
            out[start:stop] = x
        except (WorkshopError, OverflowError, FloatingPointError) as exc:
            if stop - start == 1:
                errors["messages"].setdefault(start, str(exc))
            else:
                mid = (start + stop) // 2
                fill(start, mid)
                fill(mid, stop)

    fill(0, len(out))
    return out


def calculate(
    source, direction, scales, *, revision="base", cache=None, max_bytes=64 << 20
):
    """Calculate stored coordinates from absolute scalar set proposals on an exact parent.

    cache, when provided by a path scan, contains the parent's decoded arrays.
    Coupled blocks always use physical parent bytes. No model forward or writes.
    """
    from .history import Project
    from .lite import Affine
    from .resident import _stamp
    from .window import read

    require(isinstance(source, (Project, Model)), "Open a project or model")
    require(
        type(direction) is list and 1 <= len(direction) <= 8192,
        "Supply 1 to 8,192 sparse coordinate changes",
    )
    require(
        type(scales) is list and 1 <= len(scales) <= 16384,
        "Supply 1 to 16,384 strengths",
    )
    require(
        len(scales) * len(direction) <= 1 << 23,
        "Reduce the strength by coordinate table",
    )
    limits = as_int(max_bytes, "read budget", 1)
    scales = np.asarray([number(x, "strength") for x in scales], "f8")
    project = source if isinstance(source, Project) else None
    model = project.model if project else source
    stamp = _stamp(model)
    if project:
        require(
            stamp == project.source_stamp, "Input file changed. Reopen the project."
        )
        project.overlay(revision)
    else:
        require(revision == "base", "A revision needs its history")
    names, indices, kinds, deltas = [], [], [], []
    seen = set()
    groups = defaultdict(list)
    independent = []
    for i, entry in enumerate(direction):
        keys(entry, ["target", "index", "delta"])
        name = name_ok(entry["target"])
        slot = model.slot(name)
        require(slot.editable, "Locked tensor " + name)
        index = entry["index"]
        require(
            type(index) is list and len(index) == len(slot.shape),
            "Choose one index per axis",
        )
        pos = _linear(slot.shape, index)
        key = (name, pos)
        require(key not in seen, "Repeated coordinate")
        seen.add(key)
        point = tuple(index)
        if cache is not None:
            require(
                name in cache and cache[name].shape == slot.shape,
                "Unknown dense path coordinate",
            )
        delta = number(entry["delta"], "delta")
        require(delta != 0, "Choose a nonzero direction")
        names.append(name)
        indices.append(point)
        kinds.append(slot.kind)
        deltas.append(delta)
        if (
            slot.kind in QUANT
            or slot.kind == "S2_E8P"
            or (slot.kind not in FLOATS and not hasattr(slot, "round_point"))
        ):
            unit, width = geometry(slot)
            block, offset = divmod(pos, unit)
            groups[(name, block)].append((i, offset))
        else:
            independent.append(i)

    initial = np.zeros(len(direction))
    desired = np.zeros((len(scales), len(direction)), dtype="f8")
    stored = desired.copy()
    errors = {"messages": {}, "invalid": np.zeros(len(scales), bool)}

    def propose(cols, old):
        initial[cols] = old
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            x = old + scales[:, None] * np.asarray([deltas[c] for c in cols])
            desired[:, cols] = x
            value = x if kinds[cols[0]] == "F64" else x.astype("<f4")
            bad = ~np.isfinite(value).all(1)
            value[bad] = old
            errors["invalid"] |= bad
        return value

    for i in independent:
        name = names[i]
        point = indices[i]
        slot = model.slot(name)
        old = (
            float(cache[name][point])
            if cache is not None
            else float(
                read(source, name, point, 1, revision=revision, max_bytes=limits)[0]
            )
        )
        v = propose([i], old)[:, 0]
        if slot.kind in FLOATS:
            with np.errstate(over="ignore", invalid="ignore"):
                data = _direct(slot, v)
            bad = ~np.isfinite(data)
            errors["invalid"] |= bad
            stored[:, i] = np.where(bad, old, data)
        else:

            def perform(s, slot=slot, point=point, v=v, old=old):
                result = slot.round_point(point, v[s])
                return np.where(v[s] == old, old, result).reshape(-1, 1)

            stored[:, i] = _project_grid(perform, [old], errors)[:, 0]

    for (name, block), members in groups.items():
        slot = model.slot(name)
        unit, width = geometry(slot)
        require(max(width, unit * 8) <= limits, "Block too large for read budget")
        head = block * width
        physical, _ = _physical(model, slot, head, width, limits)
        raw = _resolve(
            project, slot, revision, physical, head, {"sparse": 0, "streamed": 0}
        )
        local = section(slot, width, block * unit)
        if isinstance(slot, Affine):
            channel = (block + slot.position) // slot.step % len(slot.scales)
            local = replace(
                local,
                scales=(slot.scales[channel],),
                zero=(slot.zero[channel],),
                position=0,
            )
        columns, positions = map(list, zip(*members))
        old = local.decode(raw).ravel()[positions]
        if cache is not None:
            loaded = [cache[name][indices[i]] for i in columns]
            require(
                np.array_equal(loaded, old),
                "The stored parent and the loaded path disagree",
            )
        values = propose(columns, old.astype("f8"))
        stored[:, columns] = _project_grid(
            lambda s, local=local, raw=raw, positions=positions, values=values: _joint(
                local, raw, positions, values[s]
            ),
            old,
            errors,
        )

    messages = errors["messages"]
    for i in np.flatnonzero(errors["invalid"]):
        messages[int(i)] = (
            "The requested value overflows storage or accumulator precision"
        )
    if messages:
        stored[list(messages)] = initial
    require(stamp == _stamp(model), "Input changed during projection")
    return Forecast(
        names,
        indices,
        kinds,
        scales,
        initial,
        desired,
        stored,
        messages,
        len(groups),
        sum(len(m) > 1 for m in groups.values()),
    )


def forecast(source, plan, *, revision="base", detail=4096, max_bytes=64 << 20):
    """Preview distinct stored outcomes of a sparse direction before screening answers."""
    keys(plan, ["direction", "scales"])
    data = calculate(
        source,
        plan["direction"],
        plan["scales"],
        revision=revision,
        max_bytes=max_bytes,
    )
    return dict(data.summary(detail=detail), revision=revision)


def stage(
    project,
    plan,
    index,
    *,
    parent="base",
    label="Stored direction",
    limits=None,
    detail=4096,
):
    """Stage one strength only after checking its predicted values and full change set."""
    keys(plan, ["direction", "scales"])
    projection = calculate(project, plan["direction"], plan["scales"], revision=parent)
    recipe = {
        "label": name_ok(label),
        "edits": projection.edits(index),
        "limits": protected(limits),
        "binding": {
            "base": project.base_id,
            "parent": parent,
            "weights": project.logical_id(parent),
        },
    }
    summary = projection.summary(detail=detail)
    result = project.stage(
        recipe, parent=parent, validate=guard(project, projection, index)
    )
    return dict(summary, revision=parent, staged=result, selected=index, recipe=recipe)


def protected(limits):
    """Shared coefficients in this workflow always keep untouched neighbors fixed."""
    require(limits is None or type(limits) is dict, "Supply recipe limits")
    result = dict(limits or {})
    require(number(result.get("collateral", 0)) >= 0, "Negative collateral limit")
    result["collateral"] = 0
    return result


def guard(project, projection, index):
    """Check every changed position against its prediction without allocating the matrix."""
    expected = defaultdict(dict)
    for j, tag in enumerate(projection.names):
        a, b = projection.before[j], projection.stored[index, j]
        if a != b:
            p = _linear(project.model.slot(tag).shape, projection.indices[j])
            expected[tag][p] = (a, b)

    def verify(pending):
        require(set(pending.names) == set(expected), "Unexpected changed tensors")
        for tag, mapping in expected.items():
            require(
                pending.metrics(tag)["changed"] == len(mapping),
                "Unexpected changed coordinate count",
            )
            seen = 0
            for pos, left, right in pending.tiles(tag):
                a = left.ravel()
                b = right.ravel()
                offsets = np.flatnonzero(a != b)
                if not len(offsets):
                    continue
                for j in offsets:
                    require(
                        mapping.get(pos + int(j)) == (a[j], b[j]),
                        "Stored value differs from forecast",
                    )
                    seen += 1
            require(seen == len(mapping), "Missing predicted changes")
        return True

    return verify
