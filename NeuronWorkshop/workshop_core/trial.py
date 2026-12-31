"""Test a model's real storage, export and exact private recovery on disposable files.

Inspect first to see the proposed scope and disk requirement. Each tested
storage family gets one nonzero change at an explicitly reported coordinate.
The test is not an optimization and never certifies model quality. Optional
runners receive only scratch copies of the baked and restored models.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .common import (
    WorkshopError,
    as_int,
    canonical,
    digest,
    is_link,
    keys,
    loads,
    name_ok,
    require,
)
from .formats import open_model
from .history import Project, verify_bake
from .resident import _stamp
from .streaming import geometry, section
from .window import _physical, read


def _family(slot):
    """Separate storage families. A family is not an assertion about all its members."""
    layout = slot.layout()
    return "/".join(
        str(x)
        for x in (
            type(slot).__name__,
            layout.get("codec"),
            slot.kind,
            layout.get("bits"),
            layout.get("group_size"),
        )
        if x is not None
    )


def _attempt(slot, tile, raw, position):
    source = tile.decode(raw)
    v = source.reshape(-1)
    nonzero = np.flatnonzero(v)
    locations = list(
        dict.fromkeys(
            [int(nonzero[len(nonzero) // 2]), int(nonzero[0]), int(nonzero[-1])]
            if len(nonzero)
            else [0]
        )
    )
    dtype = np.float64 if slot.kind == "F64" else np.float32
    for i in locations:
        old = float(v[i])
        options = (-old, old * 0.5, old * 1.5) if old else (1.0, -1.0, 0.01, -0.01)
        for change in options:
            if not math.isfinite(change) or abs(change) > np.finfo(dtype).max:
                continue
            desired = source.astype(dtype, copy=True)
            desired.flat[i] = change
            if not desired.flat[i] or desired.flat[i] == old:
                continue
            try:
                updated = tile.encode(desired, raw, protect=True)
            except (WorkshopError, OverflowError, FloatingPointError):
                # A proposal may exceed the fixed grid's bounds. No file was written.
                continue
            actual = tile.decode(updated).ravel()
            new = float(actual[i])
            if new != old and new != 0 and np.count_nonzero(actual != v) == 1:
                index = list(map(int, np.unravel_index(position + i, slot.shape)))
                return dict(
                    tensor=slot.name,
                    index=index,
                    before=old,
                    request=float(desired.flat[i]),
                    stored=new,
                )


def _search(model, slot, limit):
    unit, width = geometry(slot)
    extent = math.prod(slot.shape)
    count = min(max(1, 64 // unit), extent // unit)
    require(count > 0 and extent % unit == 0, "Unsupported storage geometry")
    if max(count * unit * 8, count * width) > limit:
        return None, "Encoded unit exceeds the preview budget"
    if slot.offset is None and slot.size > limit:
        return None, "Virtual member exceeds the preview budget"
    for start in dict.fromkeys(
        [0, (extent // unit - count) // 2, extent // unit - count]
    ):
        raw, _ = _physical(model, slot, start * width, count * width, limit)
        pos = start * unit
        trial = _attempt(slot, section(slot, len(raw), pos), raw, pos)
        if trial is not None:
            return trial, None
    return None, "No isolated, nonzero change survived the sampled grid"


def _choose(model, names, max_bytes):
    limit = as_int(max_bytes, "preview bytes", 1)
    selected = names is not None
    if selected:
        require(type(names) in (list, tuple) and names, "Name at least one tensor")
        for name in names:
            model.slot(name_ok(name))
        require(len(names) == len(set(names)), "Repeated tensor")
    groups = {}
    locked = 0
    for name, slot in model.slots.items():
        if not slot.editable:
            locked += 1
        elif not selected or name in names:
            tag = name if selected else _family(slot)
            groups.setdefault(tag, []).append(slot)
    probes = []
    skipped = []
    for tag, slots in groups.items():
        for slot in sorted(slots, key=lambda s: (s.size, s.name))[:12]:
            result, reason = _search(model, slot, limit)
            if result is not None:
                probes.append(
                    dict(storage=_family(slot), candidates=len(slots), **result)
                )
                break
        else:
            skipped.append(dict(group=tag, candidates=len(slots), reason=reason))
    return probes, skipped, locked


def _plan(model, *, names=None, max_bytes=256 << 20):
    stamp = _stamp(model)
    probes, skipped, locked = _choose(model, names, max_bytes)
    require(stamp == _stamp(model), "The input changed during planning")
    size = sum(row[2] for row in stamp)
    return dict(
        type="workshop.compatibility.v1",
        format=model.format,
        scope="specified tensors" if names else "one per storage family",
        files=len(model.files),
        size=size,
        temporary_estimate=3 * size + (8 << 20),
        tensors=len(model.slots),
        locked=locked,
        skipped=skipped,
        probes=probes,
        planned=True,
        executed=False,
        graded=False,
        passed=None,
    )


def plan(source, *, names=None, max_bytes=256 << 20, trusted=False):
    """Sample representative blocks. No files, history or private workspace are created."""
    return _plan(open_model(source, trusted=trusted), names=names, max_bytes=max_bytes)


def _responses(runtime, inputs, final, base):
    from .evaluation import _request, _rows

    spec = loads(canonical(inputs))
    keys(spec, ["inputs"], ["batch_size", "repeats"])
    xs = spec["inputs"]
    require(type(xs) is list and xs, "Supply example inputs to run a native check")
    n = len(xs)
    width = as_int(spec.get("batch_size", 1), "batch size", 1, n)
    repeats = as_int(spec.get("repeats", 2), "repeats", 2, 128)
    panel = dict(
        context="isolated", cases=[dict(id=str(i), input=x) for i, x in enumerate(xs)]
    )
    identity = runtime.identity

    def measure(path):
        runs = []
        for i in range(repeats):
            request = _request(panel, width, i)
            response = loads(canonical(runtime(path, request)))
            rows = _rows(panel, identity, width, i, response, graded=False)
            require(
                runtime.identity == identity, "The runtime changed during its check"
            )
            runs.append(
                [
                    (
                        row["stop"],
                        digest(row["ids"]),
                        digest(row["answer"]),
                        digest(row["prompt_ids"]),
                    )
                    for row in (rows[str(k)] for k in range(n))
                ]
            )
        return runs

    a, b = measure(base), measure(final)
    incomplete = unstable = different = 0
    for j in range(n):
        for obs in a + b:
            require(obs[j][3] == a[0][j][3], "The runtime changed input tokens")
        incomplete += int(any(t[j][0] != "stop" for t in a + b))
        unstable += int(any(any(t[j] != runs[0][j] for t in runs) for runs in (a, b)))
        different += int(a[0][j][2] != b[0][j][2])
    return dict(
        cases=n,
        batch_size=width,
        repeats=repeats,
        loaded=True,
        incomplete=incomplete,
        unstable=unstable,
        different_first_pass=different,
        graded=False,
    )


def run(
    source,
    *,
    names=None,
    max_bytes=256 << 20,
    trusted=False,
    scratch=None,
    runner=None,
    inputs=None,
    expect=None,
):
    """Rehearse an actual scratch bake with a clean history, independent reversal and reload.

    A failure, missing family or unresolved proposal never returns a blanket
    success. A successful storage trial does not certify untested tensors.
    Full-file integrity checks are included. Scratch is an existing directory.
    """
    require(
        (runner is None) == (inputs is None), "Pass both runtime and inputs or neither"
    )
    path = Path(source).absolute()
    model = open_model(path, trusted=trusted)
    report = _plan(model, names=names, max_bytes=max_bytes)
    if not report["probes"]:
        return dict(
            report, passed=False, reason="No eligible storage group passed planning"
        )
    work = Path(tempfile.gettempdir() if scratch is None else scratch).absolute()
    require(work.is_dir() and not is_link(work), "Use an existing scratch folder")
    work = work.resolve()
    require(
        model.entry or not work.is_relative_to(model.path),
        "Use scratch outside the model directory",
    )
    free = shutil.disk_usage(work).free
    require(
        free >= report["temporary_estimate"],
        "Choose scratch with space for three copies plus eight MiB",
    )
    with tempfile.TemporaryDirectory(dir=work, prefix="nw-trial-") as name:
        root = Path(name)
        p = Project(path, root / "history", trusted=trusted)
        require(
            expect is None or p.base_id == expect, "The selected project base changed"
        )
        require(
            p.model.schema() == model.schema() and p.model.files == model.files,
            "The model layout changed during planning",
        )
        for step in report["probes"]:
            value = read(p, step["tensor"], step["index"], 1, max_bytes=max_bytes)
            require(float(value[0]) == step["before"], "Weight changed during planning")
        edits = [
            dict(
                target=row["tensor"], op="set", slice=row["index"], value=row["request"]
            )
            for row in report["probes"]
        ]
        r = p.stage(
            dict(
                edits=edits,
                label="Disposable compatibility check",
                limits=dict(collateral=0, erased=0, changed=1),
            )
        )
        changes = p.ledger.read(r)["changes"]
        require(
            len(changes) == len(edits)
            and all(row["metrics"]["changed"] == 1 for row in changes),
            "Unexpected physical changes",
        )
        release = root / "trial"
        p.bake(r, release, weights_only=True, recovery=True)
        receipt, final = verify_bake(release, trusted=trusted)
        for step in report["probes"]:
            observed = read(
                final, step["tensor"], step["index"], 1, max_bytes=max_bytes
            )
            require(
                float(observed[0]) == step["stored"],
                "Reopened a different stored value",
            )
        from .rescue import info, restore

        recovery = info(release)
        backup = root / "restored"
        restore(release, backup, sha256=recovery["sha256"])
        original = open_model(backup / p.model.entry, trusted=trusted)
        require(
            original.snapshot() == p.ledger.initial,
            "Original did not recover byte for byte",
        )
        tested = None
        if runner is not None:
            tested = _responses(runner, inputs, final.path, original.path)
            p._check_materialized(final, receipt["snapshot"])
            p._check_materialized(original, p.ledger.initial)
        p.verify_base()
        report.update(
            executed=True,
            base=p.base_id,
            revision=r,
            model_id=receipt["model_id"],
            recovery_bytes=recovery["patch_bytes"],
            native_check=tested,
            exact_files=True,
            verified_changes=len(changes),
            input_unchanged=True,
            passed=not report["skipped"]
            and (tested is None or not tested["incomplete"] and not tested["unstable"]),
        )
    return report
