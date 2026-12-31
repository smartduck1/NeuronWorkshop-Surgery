"""Refuse hard regressions, then lift the weakest score of a joint edit.

A single soft violation and a wrong answer may have very different
consequences. State absolute requirements independently of preference.
An exact optimum assumes verified scopes, fixed cases, and full coverage
of each local assignment. Large dependency joins can still be infeasible.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .choice_graph import solve, Solution
from .scope_grid import Schedule, _cpu
from .object_store import require


@dataclass(frozen=True)
class Optimum:
    choice: Solution | None
    realized: torch.Tensor | None
    minimum: float | None
    report: dict


@torch.no_grad()
def maximize(
    schedule, scores, eligible, *, reward=None, cost=None, allowed=None, max_bytes=512 * 1024**2
):
    """First enforce all hard requirements. Then maximize the minimum.

    scores is [runs,cases] or [runs,cases,metrics]. eligible is a Boolean
    [runs,cases] for hard requirements. The tie breaker is integer reward
    minus the edit cost from choice_graph.solve. Include an unchanged
    baseline if holding the original is an acceptable option. Inspect the
    minimum before exporting. Passing eligibility does not imply a desired
    numerical floor can be met.
    """
    require(
        isinstance(schedule, Schedule)
        and _cpu(scores)
        and scores.is_floating_point()
        and scores.ndim in (2, 3)
        and _cpu(eligible)
        and eligible.shape == scores.shape[:2]
        and eligible.dtype == torch.bool
        and type(max_bytes) is int
        and max_bytes > 0,
        "need floating objective and complete eligibility flags",
    )
    limit = max_bytes - 64 * scores.numel() - 8192
    schedule.verify(scores, max_bytes=limit)
    schedule.verify(eligible, max_bytes=limit)
    raw = scores if scores.ndim == 2 else scores.amin(-1)
    if reward is None:
        reward = torch.zeros_like(eligible, dtype=torch.long)
    empty = torch.zeros_like(eligible, dtype=torch.long)

    def trial(cut, final=False):
        invalid = ~eligible
        if cut is not None:
            invalid = invalid | (raw < cut)
        return solve(
            schedule,
            reward if final else empty,
            breach=invalid,
            cost=cost if final else None,
            allowed=allowed,
            max_bytes=limit,
        )

    # Validate the tie breaker even if hard constraints turn out to conflict.
    start = trial(None, True)
    if start.report["breaches"]:
        return Optimum(
            None,
            None,
            None,
            dict(
                status="no eligible assignment",
                necessary_breaches=start.report["breaches"],
                calls=1,
            ),
        )
    candidates = raw[eligible].unique(sorted=True)
    left = 0
    right = len(candidates)
    calls = 1
    while right - left > 1:
        mid = (left + right) // 2
        calls += 1
        q = trial(candidates[mid])
        if q.report["breaches"]:
            right = mid
        else:
            left = mid
    best = trial(candidates[left], True)
    q = schedule.predict(scores, best.choice[None], max_bytes=limit)[0]
    flags = schedule.predict(eligible, best.choice[None], max_bytes=limit)[0]
    require(
        not best.report["breaches"] and bool(flags.all()) and q.amin() == candidates[left],
        "optimizer disagrees with replay",
    )
    minimum = float(q.amin())
    positions = q == minimum
    by_case = positions if q.ndim == 1 else positions.any(1)
    return Optimum(
        best,
        q,
        minimum,
        dict(
            status="selected",
            calls=calls + 1,
            minimum=minimum,
            unique=len(candidates),
            binding=int(by_case.sum()),
            first_tight=int(torch.where(by_case)[0][0]),
            tie_break=best.report,
        ),
    )
