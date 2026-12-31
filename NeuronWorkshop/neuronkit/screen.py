"""Paired evidence with explicit regressions. All input sets must use matching case order."""

import itertools


def changes(before, after):
    a, b = list(before), list(after)
    if not a or len(a) != len(b) or any(type(x) is not bool for x in a + b):
        raise ValueError("supply two equal panels of booleans")
    return dict(
        n=len(a),
        baseline=sum(a),
        candidate=sum(b),
        wins=[i for i, (x, y) in enumerate(zip(a, b)) if y and not x],
        losses=[i for i, (x, y) in enumerate(zip(a, b)) if x and not y],
    )


def choose(reference, candidates, *, require_gain=True):
    """Re-rank fully executed candidates, rejecting any protected failures. Returns None when no improvement is safe."""
    rows = []
    for label, observations in candidates.items():
        if set(observations) != set(reference) or "task" not in reference:
            raise ValueError("supply matching task and guard panels")
        panels = {k: changes(reference[k], observations[k]) for k in reference}
        lost = sum(len(v["losses"]) for v in panels.values())
        gained = len(panels["task"]["wins"])
        rows.append(
            dict(
                name=label,
                panels=panels,
                eligible=lost == 0 and (not require_gain or gained > 0),
                gains=gained,
                losses=lost,
            )
        )
    rows.sort(key=lambda r: (not r["eligible"], r["losses"], -r["gains"], r["name"]))
    return dict(
        selected=next((r["name"] for r in rows if r["eligible"]), None), ranking=rows
    )


def conservative_gates(base, direction):
    """Bounded preference for larger existing gate margins and smaller direction changes."""
    for gain, turn in [
        (1.0, 0.0),
        (1.5, 0.0),
        (2.0, 0.0),
        (4.0, 0.0),
        (1.5, 0.10),
        (2.0, 0.25),
        (2.0, 0.5),
        (4.0, 0.5),
    ]:
        yield (gain, turn), gain * base + turn * direction
