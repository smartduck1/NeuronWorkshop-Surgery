"""Select cooperating connections from single-case and pairwise proposals.

Solve a sparse mixed-integer maximin problem on actual rounded choices.
Protect every row by its own loss allowance. Different winners can use
different connections into one source neuron. Bounds and optimality are
conditional on this candidate pool and the additive local approximation.
A feasible blend needs independent full-model replay before adoption.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import math
import numpy as np
import torch
from .needle import Choice, Finder, _inside
from .object_store import require


def _real(x):
    return type(x) in (int, float) and math.isfinite(x)


def _combine(bank, chosen, targets, discount, retention, goal):
    # Use one accumulation order for a live search and an archived replay,
    # even if the underlying matrix is Fortran contiguous.
    total = np.zeros(len(bank._g), dtype=np.float64)
    guarded = total.copy()
    for item in chosen:
        contribution = bank.score(item).numpy()
        total += contribution
        guarded += contribution - discount * np.abs(contribution)
    strength = float((guarded[list(targets)] / np.asarray(goal)).min())
    clearance = float((guarded + retention * bank._g).min())
    require(
        np.isfinite(total).all()
        and np.isfinite(guarded).all()
        and math.isfinite(strength)
        and math.isfinite(clearance),
        "nonfinite cooperation",
    )
    return torch.from_numpy(total), torch.from_numpy(guarded), strength, clearance


@dataclass(frozen=True)
class Limits:
    targets: tuple[int, ...]
    goal: tuple[float, ...]
    discount: float
    retention: float
    budget: int
    fanout: int | None
    fanin: int | None

    def verify(self, source, chosen):
        """Recompute the aggregation and all combinatorial constraints."""
        items = len(chosen)
        require(
            isinstance(source, Finder)
            and type(self.budget) is int
            and 0 < items <= self.budget
            and all(isinstance(c, Choice) and c.old != c.value for c in chosen)
            and len(set((i.row, i.column) for i in chosen)) == items
            and _real(self.discount)
            and 0.0 <= self.discount < 1.0
            and _real(self.retention)
            and 0.0 <= self.retention <= 1.0
            and self.targets
            and len(set(self.targets)) == len(self.targets) == len(self.goal)
            and all(type(k) is int and 0 <= k < len(source._a) for k in self.targets)
            and all(_real(v) and 1.0e-20 <= v <= 1.0e20 for v in self.goal),
            "invalid group budget or goals",
        )
        for cap, key in [(self.fanout, "column"), (self.fanin, "row")]:
            if cap is None:
                continue
            counts = defaultdict(int)
            for c in chosen:
                counts[getattr(c, key)] += 1
            require(type(cap) is int and max(counts.values()) <= cap, "wiring fan limit")
        return _combine(source, chosen, self.targets, self.discount, self.retention, self.goal)


@dataclass(frozen=True)
class Group:
    selected: tuple[Choice, ...]
    nominal: torch.Tensor
    discounted: torch.Tensor
    gain: float
    slack: float
    report: dict
    limits: Limits | None = None

    def patch(self, model, parameter, source):
        """Build a reversible Ledger patch. Verify original dtype and matrix."""
        a = model.get_parameter(parameter)
        require(
            isinstance(source, Finder)
            and source.matches(a.detach().cpu())
            and self.selected
            and self.report["status"] == "verified",
            "invalid baseline or empty group",
        )
        require(isinstance(self.limits, Limits), "missing group limits")
        z, g, strength, slack = self.limits.verify(source, self.selected)
        require(
            torch.equal(z, self.nominal)
            and torch.equal(g, self.discounted)
            and strength == self.gain
            and slack == self.slack
            and strength > 0.0
            and slack >= 0.0,
            "group evidence differs or no longer passes",
        )
        ids = []
        values = []
        for item in self.selected:
            ids.append(item.row * a.size(1) + item.column)
            values.append(item.value)
        require(len(set(ids)) == len(ids), "repeated coordinate")
        return {parameter: (ids, torch.tensor(values, dtype=a.dtype))}


def _rows(bank, choices, scales):
    out = {}
    dtype = bank._w.dtype
    for move in choices:
        require(
            isinstance(move, Choice)
            and type(move.row) is int
            and type(move.column) is int
            and _real(move.old)
            and 0 <= move.row < len(bank._w)
            and 0 <= move.column < bank._w.shape[1]
            and move.old == float(bank._w[move.row, move.column])
            and _real(move.value)
            and abs(move.value) <= min(1.0e60, float(np.finfo(dtype).max))
            and move.value != move.old,
            "invalid or stale proposal",
        )
        delta = move.value - move.old
        sign = 1.0 if delta > 0.0 else -1.0
        mag = np.asarray(scales, dtype="d") * abs(delta)
        v, r = _inside(np.full_like(mag, move.old), np.full_like(mag, sign), mag, dtype)
        for value, d in zip(v, r):
            if d > 0.0:
                key = (move.row, move.column, float(value))
                out[key] = (move.old, value - move.old)
    return out


def cooperate(
    bank,
    choices,
    targets,
    *,
    budget=4,
    scales=(1.0,),
    discount=0.1,
    retention=0.75,
    goal=None,
    fanout=None,
    fanin=None,
    seconds=10.0,
    nodes=50000,
    max_bytes=512 * 1024**2,
):
    """Maximize the smallest discounted target increase divided by a goal.

    Retention is the fraction of each supplied slack that may be spent.
    Discount subtracts a fraction of the absolute contribution of each
    coordinate before aggregation. This heuristic discourages cancellation.
    fanout caps coordinates per input. fanin caps them per output. No
    contribution is silently pruned after the solver. A timeout can leave
    a feasible incumbent with no claim of global optimality.
    """
    require(
        isinstance(bank, Finder)
        and isinstance(choices, (list, tuple))
        and choices
        and isinstance(targets, (list, tuple))
        and targets
        and all(type(x) is int and 0 <= x < len(bank._a) for x in targets)
        and len(set(targets)) == len(targets)
        and isinstance(scales, (list, tuple))
        and scales
        and all(_real(z) and 0.0 < z <= 1.0 for z in scales)
        and all(type(s) is int and s > 0 for s in (budget, nodes, max_bytes))
        and all(v is None or type(v) is int and v > 0 for v in (fanin, fanout))
        and _real(seconds)
        and seconds > 0.0
        and _real(discount)
        and 0.0 <= discount < 1.0
        and _real(retention)
        and 0.0 <= retention <= 1.0,
        "invalid cooperation search",
    )
    if goal is None:
        goal = [1.0] * len(targets)
    require(
        isinstance(goal, (list, tuple))
        and len(goal) == len(targets)
        and all(_real(v) and 1.0e-20 <= v <= 1.0e20 for v in goal),
        "bad goal scaling",
    )
    require(len(choices) * len(scales) * 1024 <= max_bytes, "too many rounded candidates")
    rows = _rows(bank, choices, scales)
    n, m = len(bank._a), len(rows)
    require(
        m > 0 and 8 * (8 * m * n + 8 * m * m + 64 * (m + n)) <= max_bytes,
        "no moves or cooperation workspace exceeded",
    )
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import csc_matrix

    coords = list(rows)
    i, j = np.asarray([k[:2] for k in coords], dtype=np.int64).T
    delta = np.array([v[1] for v in rows.values()])
    vals = bank._a[:, i].astype("d")
    vals *= bank._b[:, j]
    vals *= delta
    conservative = vals - discount * np.abs(vals)
    require(np.isfinite(conservative).all(), "response overflow")
    slack = bank._g * retention
    needed = np.zeros(n, dtype=np.float64)
    needed[list(targets)] = goal
    # Guard screening by the sum of the k most damaging effects, even
    # allowing mutually exclusive choices. Check every row after solving.
    b = min(m, budget)
    hazard = np.maximum(-conservative, 0.0)
    hazard.partition(m - b, axis=1)
    worst = hazard[:, m - b :].sum(1)
    selected = (worst > slack * 0.99999999) | (needed > 0.0)
    del hazard
    groups = []
    for keys, capacity in [(zip(i, j), 1), (i, fanin), (j, fanout)]:
        if capacity is None:
            continue
        by = defaultdict(list)
        for k, g in enumerate(keys):
            by[g].append(k)
        groups.extend((v, capacity) for v in by.values() if len(v) > capacity)
    groups.append((np.arange(m), b))
    matrix = np.zeros((len(groups), m + 1))
    for h, (indices, _) in enumerate(groups):
        matrix[h, indices] = 1.0
    edges = np.column_stack((-conservative[selected], needed[selected]))
    bounds = np.where(needed > 0.0, 0.0, slack)[selected]
    restrictions = [
        LinearConstraint(csc_matrix(edges), -np.inf, bounds),
        LinearConstraint(csc_matrix(matrix), -np.inf, np.asarray([t for _, t in groups])),
    ]
    result = milp(
        np.r_[np.zeros(m), -1.0],
        integrality=np.r_[np.ones(m), 0.0],
        bounds=Bounds(np.zeros(m + 1), np.r_[np.ones(m), np.inf]),
        constraints=restrictions,
        options=dict(mip_rel_gap=0.0, node_limit=nodes, time_limit=float(seconds)),
    )
    code = int(result.status)

    def empty(msg):
        zeros = torch.zeros(n, dtype=torch.float64)
        return Group(
            (),
            zeros,
            zeros.clone(),
            0.0,
            float(slack.min()),
            dict(status=msg, solver=code, choices=m),
        )

    if result.x is None:
        return empty("unresolved")
    x = result.x[:-1]
    flags = x > 0.5
    hits = np.flatnonzero(flags)
    if not len(hits):
        return empty("empty")
    require(
        len(hits) <= b
        and bool((np.abs(x - flags.astype("d")) < 1.0e-5).all())
        and all(flags[q].sum() <= r for q, r in groups),
        "nonintegral or conflicting selections",
    )
    chosen = []
    for ix in hits:
        r, s, value = coords[ix]
        source = rows[coords[ix]][0]
        col = vals[targets, ix]
        chosen.append(Choice(r, s, source, value, float(col.min()), -1, targets[int(col.argmin())]))
    limits = Limits(tuple(targets), tuple(goal), discount, retention, budget, fanout, fanin)
    nominal, guarded, margin, clearance = limits.verify(bank, chosen)
    if margin <= 0.0 or clearance < 0.0:
        return empty("roundoff or no gain")
    bound = getattr(result, "mip_dual_bound", None)
    upper = -float(bound) if bound is not None and math.isfinite(bound) else None
    report = dict(
        status="verified",
        solver=code,
        optimal=bool(result.success) and code == 0,
        selected=len(chosen),
        choices=m,
        rows=n,
        active=int(selected.sum()),
        relaxation=upper,
        priority=margin,
        slack=clearance,
    )
    return Group(tuple(chosen), nominal, guarded, margin, clearance, report, limits)
