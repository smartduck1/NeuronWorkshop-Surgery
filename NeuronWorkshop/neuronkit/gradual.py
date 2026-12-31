"""Progressive connection trials with per-case protection, recursive isolation and replay."""

from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
import json, math
import torch
from .graft import Surgery, _require


def units(plan, tie=None):
    """Repeat a label to make incoming rows, outgoing columns or a whole bank move together."""
    _require(
        isinstance(plan, Surgery) and plan.edits and not plan.active,
        "need an inactive nonempty Surgery",
    )
    names = {e.name for e in plan.edits}
    _require(tie is None or set(tie) == names, "supply one label for every slice")
    out = {}
    for e in plan.edits:
        ids = e.ids.tolist()
        labels = [f"{e.name}[{i}]" for i in ids] if tie is None else list(tie[e.name])
        _require(
            len(labels) == len(ids) and all(isinstance(k, str) and k for k in labels),
            "invalid neuron labels in tensor",
        )
        out[e.name] = labels
    return out


@torch.no_grad()
def interpolate(plan, strengths, *, tie=None):
    """Make a fresh trial from the original bytes each time. Missing labels are held at zero."""
    names = units(plan, tie)
    _require(set(strengths) <= set(sum(names.values(), [])), "unknown neuron")
    _require(
        all(type(x) in (int, float) and 0 <= x <= 1 for x in strengths.values()),
        "strength outside [0,1]",
    )
    proposed = Surgery(plan.net)
    for e in plan.edits:
        plan._check(e, e.old)
        labels = names[e.name]
        active = [j for j, k in enumerate(labels) if strengths.get(k, 0) > 0]
        if not active:
            continue
        ids = torch.tensor(active)
        old, new = [a.index_select(e.axis, ids) for a in (e.old, e.new)]
        shape = [1] * old.ndim
        shape[e.axis] = len(active)
        dtype = torch.float64 if old.dtype == torch.float64 else torch.float32
        mix = torch.tensor([strengths[labels[j]] for j in active], dtype=dtype).view(
            shape
        )
        val = torch.lerp(old.to(dtype), new.to(dtype), mix).to(old.dtype)
        val = torch.where(mix == 1, new, val)
        proposed.stage(e.name, e.axis, e.ids[ids], val)
    return proposed if proposed.edits else None


def _scores(v, expected=None):
    _require(
        isinstance(v, Mapping)
        and v
        and all(isinstance(k, str) and k and type(p) is bool for k, p in v.items()),
        "return a nonempty mapping of case names to Python bools",
    )
    if expected is not None:
        _require(set(v) == set(expected), "case set changed between trials")
    return dict(v)


@torch.no_grad()
def gradual(
    plan,
    measure,
    *,
    tie=None,
    groups=None,
    group_size=4,
    steps=(0.25, 0.5, 0.75, 1.0),
    budget=128,
    pair_budget=4,
    retry_rounds=1,
    folder=None,
):
    """Increase all groups one rung at a time. A regression causes a split against the same state.
    Supply a deterministic callback that scores each individual case. No result is installed.
    Budget counts exploratory measurements, separate from baseline, final replay and rollback.
    """
    _require(not plan.net.training, "set the model to eval first")
    names = units(plan, tie)
    order = list(dict.fromkeys(u for labels in names.values() for u in labels))
    _require(
        type(group_size) is int
        and group_size > 0
        and type(budget) is int
        and budget > 0
        and type(pair_budget) is int
        and pair_budget >= 0
        and type(retry_rounds) is int
        and 0 <= retry_rounds <= 64,
        "invalid trial budget or group size",
    )
    levels = list(steps)
    _require(
        len(levels) >= 2
        and all(
            type(x) in (float, int) and math.isfinite(x) and 0 < x <= 1 for x in levels
        )
        and levels == sorted(set(levels))
        and levels[-1] == 1.0,
        "use strictly increasing steps ending at 1",
    )
    buckets = (
        [order[j : j + group_size] for j in range(0, len(order), group_size)]
        if groups is None
        else [list(g) for g in groups]
    )
    flat = [x for g in buckets for x in g]
    _require(
        all(buckets) and len(flat) == len(order) and set(flat) == set(order),
        "groups must partition all labels",
    )
    directory = Path(folder) if folder is not None else None
    if directory:
        directory.mkdir(parents=True, exist_ok=False)
    for e in plan.edits:
        plan._check(e, e.old)
    base = _scores(measure(plan.net))
    current = base.copy()
    strength = {k: 0.0 for k in order}
    attempts = []
    links = []
    pairs = 0
    exhausted = False
    revision = 0

    def score(candidate):
        if candidate is None:
            return _scores(measure(plan.net), base)
        with candidate.trial() as model:
            return _scores(measure(model), base)

    def record(row):
        if directory:
            with (directory / "trials.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")

    if directory:
        patch_hash = plan.save(directory / "target.safetensors")
        record(
            dict(
                target=patch_hash,
                baseline=base,
                labels=names,
                groups=buckets,
                levels=levels,
            )
        )

    class Stop(Exception):
        pass

    def attempt(group, target, kind, commit=True):
        nonlocal current, revision
        if len(attempts) >= budget:
            raise Stop
        state = strength.copy()
        for k in group:
            state[k] = target
        trial = interpolate(plan, state, tie=names)
        after = score(trial)
        lost = sorted(k for k, v in current.items() if v and not after[k])
        won = sorted(k for k, v in current.items() if not v and after[k])
        row = dict(
            id=len(attempts) + 1,
            parent=revision,
            group=group,
            level=target,
            kind=kind,
            won=won,
            lost=lost,
            accepted=bool(commit and not lost),
            correct=sum(after.values()),
        )
        if row["accepted"]:
            if directory:
                targetfile = "step-%04d.safetensors" % row["id"]
                row.update(file=targetfile, sha256=trial.save(directory / targetfile))
            strength.update(state)
            current = after
            revision = row["id"]
        attempts.append(row)
        record(row)
        return row

    def advance(group, target, kind="group"):
        row = attempt(group, target, kind)
        if row["accepted"] or len(group) == 1:
            return
        mid = len(group) // 2
        left, right = group[:mid], group[mid:]
        # Test siblings independently before allowing either to change the parent.
        a = attempt(left, target, "diagnostic", False)
        b = attempt(right, target, "diagnostic", False)
        links.append(
            dict(
                failed=row["id"],
                left=a["id"],
                right=b["id"],
                joint_only=sorted(set(row["lost"]) - set(a["lost"]) - set(b["lost"])),
            )
        )
        for part in (left, right):
            advance(part, target, "split")

    try:
        prev = 0.0
        for level in levels:
            for group in buckets:
                ready = [k for k in group if strength[k] == prev]
                if ready:
                    advance(ready, level)
            waiting = [k for k in order if strength[k] == prev]
            for a, b in combinations(waiting, 2):
                if pairs >= pair_budget:
                    break
                if strength[a] != prev or strength[b] != prev:
                    continue
                pairs += 1
                attempt([a, b], level, "paired retry")
            prev = level
        # A later peer can release a constraint. Retry only against changed parents.
        for _ in range(retry_rounds):
            start = revision
            prev = 0.0
            for level in levels:
                for bucket in buckets:
                    ready = [k for k in bucket if strength[k] == prev]
                    if not ready:
                        continue
                    if any(
                        a["parent"] == revision
                        and a["group"] == ready
                        and a["level"] == level
                        and a["kind"] != "diagnostic"
                        for a in attempts
                    ):
                        continue
                    advance(ready, level, "after peers")
                prev = level
            if start == revision:
                break
    except Stop:
        exhausted = True
    candidate = interpolate(plan, strength, tie=names)
    _require(score(candidate) == current, "final replay differs from accepted state")
    _require(
        _scores(measure(plan.net), base) == base,
        "baseline did not reproduce after rollback",
    )
    for e in plan.edits:
        plan._check(e, e.old)
    report = dict(
        baseline=base,
        final=current,
        steps=levels,
        retry_rounds=retry_rounds,
        budget=budget,
        pair_budget=pair_budget,
        labels=names,
        groups=buckets,
        attempts=attempts,
        interactions=links,
        levels=strength,
        revision=revision,
        incomplete=[k for k in order if strength[k] < 1.0],
        exhausted=exhausted,
        gained=sorted(k for k in base if current[k] and not base[k]),
        lost=sorted(k for k in base if base[k] and not current[k]),
        complete=all(v == 1.0 for v in strength.values()),
        rollback=True,
    )
    if directory:
        if candidate is not None:
            report["sha256"] = candidate.save(directory / "selected.safetensors")
        with (directory / "report.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    return candidate, report
