"""Select interacting changes from an exact local response schedule.

Use scope_grid.plan and complete its measurements first. Each reward
is an integer. Count protected failures first, then maximize total reward
minus the supplied unary costs. Exact bucket elimination can still require
exponential space on a wide interaction graph. Refuse oversized joins.
All optimality refers to the declared scopes and observations only.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require
from .scope_grid import Schedule, _cpu


@dataclass(frozen=True)
class Solution:
    choice: torch.Tensor
    credit: torch.Tensor
    violations: torch.Tensor
    report: dict


def _ordering(m, regions):
    links = [set() for _ in range(m)]
    for region in regions:
        for k in region:
            links[k].update(set(region) - {k})
    remaining = set(range(m))
    while remaining:
        picked = min(remaining, key=lambda k: (len(links[k]), -k))
        neighbors = tuple(sorted(links[picked]))
        yield picked, neighbors
        remaining.remove(picked)
        for k in neighbors:
            links[k].discard(picked)
            links[k].update(set(neighbors) - {k})


def _bound(z):
    a = int(z.amin())
    b = int(z.amax())
    return max(-a, b)


@torch.no_grad()
def solve(schedule, reward, *, breach=None, cost=None, allowed=None, max_bytes=512 * 1024**2):
    """Supply int64 [runs, cases] reward and optional Boolean breach flags.

    cost and allowed have shape [variables, levels]. Choices must be
    independently allowable before supplying any interaction evidence.
    With multiple optima, prefer the smaller setting in reverse elimination
    order. Inspect violations before treating a choice as feasible.
    """
    require(
        isinstance(schedule, Schedule) and type(max_bytes) is int and max_bytes > 0,
        "need a scope schedule and a memory budget",
    )
    runs, m = schedule.settings.shape
    n, l = schedule.cases, schedule.levels
    require(
        _cpu(reward)
        and reward.shape == (runs, n)
        and reward.dtype == torch.long
        and (
            breach is None
            or _cpu(breach)
            and breach.shape == reward.shape
            and breach.dtype == torch.bool
        )
        and (
            allowed is None
            or _cpu(allowed)
            and allowed.shape == (m, l)
            and allowed.dtype == torch.bool
        )
        and (cost is None or _cpu(cost) and cost.shape == (m, l) and cost.dtype == torch.long),
        "invalid score, breach, allowed settings or cost table",
    )
    schedule.verify(reward, max_bytes=max_bytes)
    if breach is not None:
        schedule.verify(breach, max_bytes=max_bytes)
    fixed = 112 * (m * l + runs * n) + 512 * (m * m + m + len(schedule.groups) + n)
    require(fixed < max_bytes, "initial tables exceed budget")
    if allowed is None:
        allowed = torch.ones((m, l), dtype=torch.bool)
    if cost is None:
        cost = torch.zeros((m, l), dtype=torch.long)
    if breach is None:
        breach = torch.zeros_like(reward, dtype=torch.bool)
    require(bool(allowed.any(1).all()), "empty setting domain")
    scale = 2 * (n * _bound(reward) + m * _bound(cost)) + 1
    require(scale * (n + 2) < 1 << 61, "excessive integer objective")
    values = reward - breach.long() * scale
    tables = [((k,), -cost[k]) for k in range(m)]
    resident = 0
    for q in schedule.groups:
        v = values.index_select(1, q.rows).sum(1).index_select(0, q.first)
        table = v.reshape((l,) * len(q.columns))
        tables.append((q.columns, table))
        resident += table.numel()
    order = list(_ordering(m, [q.columns for q in schedule.groups]))
    width = max(len(q) for _, q in order)
    largest = 0
    total = 0
    history = []
    for k, axes in order:
        space = l ** (len(axes) + 1)
        need = fixed + 8 * (resident + 6 * space)
        require(need <= max_bytes, "interaction width exceeds elimination budget")
        total += space
        largest = max(largest, space)
        joint = tuple(sorted((k, *axes)))
        here = [(members, v) for members, v in tables if k in members]
        tables = [(members, v) for members, v in tables if k not in members]
        target = torch.zeros((l,) * len(joint), dtype=torch.long)
        for members, v in here:
            target += v.view(tuple(l if a in members else 1 for a in joint))
        axis = joint.index(k)
        shape = [1] * len(joint)
        shape[axis] = l
        target.masked_fill_(~allowed[k].view(shape), -(1 << 62))
        peak = target.amax(dim=axis)
        choice = target.argmax(dim=axis)
        history.append((k, axes, choice))
        tables.append((axes, peak))
        resident += 2 * peak.numel()
        del here, target
    require(all(not axes for axes, _ in tables), "incomplete variable elimination")
    best = sum(int(v) for _, v in tables)
    assignment = torch.full((m,), -1, dtype=torch.long)
    for k, axes, q in reversed(history):
        point = tuple(int(assignment[a]) for a in axes)
        require(all(i >= 0 for i in point), "unavailable traceback")
        assignment[k] = int(q[point])
    row = torch.arange(m)
    require(bool(allowed[row, assignment].all()), "invalid traceback")
    runs = schedule.owners(assignment[None], max_bytes=max_bytes)[0]
    ix = torch.arange(n)
    income = reward[runs, ix]
    errors = breach[runs, ix]
    price = int(cost[row, assignment].sum())
    gross = int(income.sum())
    missing = int(errors.sum())
    require(gross - price - scale * missing == best, "traceback and observed objective disagree")
    rec = dict(
        breaches=missing,
        credit=gross,
        cost=price,
        net=gross - price,
        width=width,
        largest_bucket=largest,
        entries=total,
        elimination=[k for k, _ in order],
        choices=schedule.report["full"],
        runs=len(schedule.settings),
    )
    return Solution(assignment, income, errors, rec)
