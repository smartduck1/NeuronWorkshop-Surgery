"""Find the smallest incompatible set of success requirements among measured checkpoints."""

from __future__ import annotations


def certificate(rows, width):
    """Each row is a bit mask of the settings which passed one requirement. Zero means none passed."""
    if not 1 <= width <= 16:
        raise ValueError("Use one to sixteen measured settings")
    full = (1 << width) - 1
    frontier = {full: ()}
    for key, mask in rows.items():
        if type(mask) is not int or not 0 <= mask <= full:
            raise ValueError("Invalid success mask")
        for possible, witness in list(frontier.items()):
            smaller = possible & mask
            if smaller not in frontier or len(frontier[smaller]) > len(witness) + 1:
                frontier[smaller] = (*witness, key)
    candidates = full
    if 0 not in frontier:
        for allowed in rows.values():
            candidates &= allowed
        return {
            "possible": [i for i in range(width) if candidates & (1 << i)],
            "witness": [],
        }
    return {"possible": [], "witness": list(frontier[0])}


def ledger(cases):
    """Require both repeats to pass. Preserve all prior and combined successes, including unstable alternative arms."""
    masks = {}
    for key, case in cases.items():
        runs = case["runs"]
        if len(runs) != 2 or any(
            len(r["votes"]) != 4 or not set(r["votes"]) <= {0, 1} for r in runs
        ):
            raise ValueError("Expected four settings and two repeats")
        masks[key] = sum(1 << j for j in range(4) if all(r["votes"][j] for r in runs))
    protected = {key: mask for key, mask in masks.items() if mask & 9}
    options = []
    for j in range(4):
        succeeds = {k for k, v in masks.items() if v & (1 << j)}
        broken = sorted(set(protected) - succeeds)
        options.append(
            {
                "id": j,
                "correct": len(succeeds),
                "broken": broken,
                "additional": sorted(succeeds - set(protected)),
            }
        )
    # Different cases sometimes need opposing changes. Report the actual overlapping successes.
    return {
        "keep": len(protected),
        "certificate": certificate(protected, 4),
        "states": options,
        "masks": masks,
        "feasible": [r["id"] for r in options if not r["broken"]],
    }
