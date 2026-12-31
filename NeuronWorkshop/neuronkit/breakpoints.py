"""Find a first miss, temporary losses, recoveries and the last sustained miss.

Use one unit throughout a trace, such as a complete board or one requested
coordinate. A probe is an observation about a representation. A transition
in this report is a lead for an intervention, never a causal verdict.
"""

from __future__ import annotations
from collections import Counter
from .graft import _require


def _rows(v, n):
    _require(
        type(v) in (list, tuple) and len(v) == n and all(t is None or type(t) is bool for t in v),
        "give one True, False or None per ID",
    )
    return tuple(v)


def _counter(counter, order):
    return {k: counter[k] for k in order}


def trace(ids, stages, *, previous=None):
    """Compare ordered observations on each ID. None stays unscored.

    'sustained' is the start of the contiguous observed failure ending
    at the final stage, not necessarily its first cause. A 'bounded'
    start has a passing predecessor (or is the first observation).
    Missing predecessors prevent exact localization. A temporary miss
    on a final success is tracked separately from a real outcome loss.
    The optional previous outcome is only used to identify gains/losses.
    """
    _require(
        type(ids) in (list, tuple)
        and ids
        and all(type(i) is str and i for i in ids)
        and len(set(ids)) == len(ids)
        and isinstance(stages, dict)
        and len(stages) >= 2
        and all(type(k) is str and k for k in stages),
        "invalid or duplicate IDs or stages",
    )
    n = len(ids)
    keys = tuple(stages)
    base = (None,) * n if previous is None else _rows(previous, n)
    values = [_rows(v, n) for v in stages.values()]
    tally = {k: Counter() for k in keys}
    first, sustained, loss = Counter(), Counter(), Counter()
    actions = Counter()
    report = []
    code = {None: "?", True: "+", False: "-"}
    for i, obs in enumerate(zip(*values, strict=True)):
        final = obs[-1]
        before = base[i]
        event = (
            "ungraded"
            if final is None or before is None
            else "retained"
            if final and before
            else "gained"
            if final
            else "lost"
            if before
            else "still_wrong"
        )
        actions[event] += 1
        initial = None
        run = None
        gaps = []
        failed = 0
        for j, state in enumerate(obs):
            name = keys[j]
            cur = tally[name]
            cur[code[state]] += 1
            if j:
                cur[code[obs[j - 1]] + code[state]] += 1
            if state is None:
                gaps.append(name)
            if state is False:
                failed += 1
                if initial is None:
                    initial = name
                    first[name] += 1
                if run is None:
                    run = j
            else:
                run = None
        start = None if run is None else keys[run]
        known = run is not None and (run == 0 or obs[run - 1] is True)
        if start is not None:
            sustained[start] += 1
            if event == "lost":
                loss[start] += 1
        salvaged = bool(failed and final is True)
        actions["recovered"] += int(salvaged)
        actions["unknown"] += int(final is None)
        actions["correct"] += int(final is True)
        actions["interrupted"] += int(bool(gaps))
        actions["uncertain_start"] += int(start is not None and not known)
        report.append(
            dict(
                id=ids[i],
                states="".join(code[t] for t in obs),
                first=initial,
                sustained=start,
                bounded=known,
                recovered=salvaged,
                unknown=gaps,
                outcome=event,
            )
        )
    series = {}
    for j, name in enumerate(keys):
        t = tally[name]
        series[name] = dict(pass_count=t["+"], fail_count=t["-"], missing=t["?"])
        if j:
            series[name].update(
                dropped=t["+-"],
                repaired=t["-+"],
                maintained=t["++"],
                failed_again=t["--"],
                uncertain=n - sum(t[k] for k in ("++", "+-", "-+", "--")),
            )
    return dict(
        size=n,
        order=list(keys),
        stages=series,
        totals=_counter(
            actions,
            (
                "gained",
                "lost",
                "retained",
                "still_wrong",
                "ungraded",
                "correct",
                "unknown",
                "interrupted",
                "recovered",
                "uncertain_start",
            ),
        ),
        first=_counter(first, keys),
        sustained=_counter(sustained, keys),
        losses=_counter(loss, keys),
        cases=report,
    )


def compare(ids, observer, *, previous=None):
    """Join per-stage mappings by exact ID instead of relying on row order."""
    _require(
        type(ids) in (list, tuple)
        and ids
        and all(type(i) is str and i for i in ids)
        and isinstance(observer, dict),
        "invalid stages or IDs",
    )
    expected = set(ids)

    def join(v):
        _require(isinstance(v, dict) and v.keys() == expected, "missing or extra observations")
        return [v[i] for i in ids]

    return trace(
        ids,
        {name: join(v) for name, v in observer.items()},
        previous=join(previous) if previous is not None else None,
    )
