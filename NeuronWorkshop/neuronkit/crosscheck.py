"""Counterfactual control design for matched questions. No model dependencies."""

from __future__ import annotations
from collections import defaultdict
from .graft import _require


def partners(keys, states, probes):
    """Build fixed-point-free involutions within equal-context groups.

    keys must pin every nuisance variable and question type. states are binary
    vectors of *outcomes*. probes[i] picks the requested coordinate. The
    returned relevant partner differs only on that coordinate. Other partners
    each differ on one non-probed coordinate. Require the full factorial set
    so a missing control cannot be silently replaced by another condition.
    """
    n = len(keys)
    _require(n and len(states) == len(probes) == n, "unaligned design")
    d = len(states[0])
    _require(
        2 <= d <= 16
        and all(len(s) == d and all(type(v) is int and v in (0, 1) for v in s) for s in states)
        and all(type(p) is int and 0 <= p < d for p in probes),
        "need checked binary outcomes and probe indices",
    )
    groups = defaultdict(dict)
    for i, (k, s, p) in enumerate(zip(keys, states, probes)):
        memo = groups[k, p]
        _require(tuple(s) not in memo, "duplicate control")
        memo[tuple(s)] = i
    _require(all(len(m) == 1 << d for m in groups.values()), "incomplete control group")
    plan = {"self": list(range(n)), "relevant": []}
    for j in range(1, d):
        plan[f"other{j}"] = []
    for k, s, p in zip(keys, states, probes):
        for j in range(d):
            target = list(s)
            target[(p + j) % d] ^= 1
            plan[f"other{j}" if j else "relevant"].append(groups[k, p][tuple(target)])
    return plan


def crossed(baseline, trial, truth, partner, *, expect):
    """Score substitutions over all cases and on pairs initially correct at both ends.

    The clean-pair denominator is selected *before* observing the trial.
    Report it with the all-case rate. A swap passes only if the resulting
    answer is the specified answer. Arbitrary changed tokens do not count.
    """
    n = len(baseline)
    _require(
        n
        and len(trial) == len(truth) == len(partner) == n
        and expect in ("self", "relevant", "irrelevant"),
        "invalid crossing",
    )
    _require(
        all(
            type(j) is int
            and 0 <= j < n
            and partner[j] == i
            and ((i == j) == (expect == "self"))
            and (truth[i] != truth[j]) == (expect == "relevant")
            for i, j in enumerate(partner)
        ),
        "broken matching, direction or expected outcome",
    )
    total = match = eligible = met = kept = flipped = changed = both = joint = 0
    for i, j in enumerate(partner):
        original = baseline[i] == truth[i]
        target = trial[i] == truth[j]
        usable = original and baseline[j] == truth[j]
        total += 1
        match += int(target)
        changed += int(trial[i] != baseline[i])
        kept += int(trial[i] == truth[i])
        eligible += int(usable)
        met += int(usable and target)
        flipped += int(original and trial[i] != truth[i])
        if usable and i <= j:
            joint += 1
            both += int(target and trial[j] == truth[i])
    return dict(
        n=total,
        expected=match,
        still_correct=kept,
        changed=changed,
        formerly_correct_lost=flipped,
        clean=eligible,
        clean_expected=met,
        clean_pairs=joint,
        both_directions=both,
    )
