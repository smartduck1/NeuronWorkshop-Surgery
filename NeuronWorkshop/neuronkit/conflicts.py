"""Find the small set of previous successes that blocks an edit.

Supply a verified scope_grid schedule with measured Boolean requirements.
For a specified missed case, try to restore it while keeping all observed
successes of a reference choice. If the requirements conflict, give one
inclusion-minimal subset and a setting that satisfies all but one member
for each omitted member. These are diagnostic witnesses, never permission
to sacrifice a result. They describe the measured settings and declared
dependencies only. A new direction can change the feasible set.

The reduction follows the divide and conquer procedure of Junker (2004).
Read the conflict from left to right in the supplied case order. There can
be other explanations of the same failure, including smaller ones.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require
from .scope_grid import Schedule, _cpu
from .choice_graph import solve


@dataclass(frozen=True)
class Conflict:
    required: torch.Tensor
    candidate: torch.Tensor
    failures: torch.Tensor
    cases: torch.Tensor
    witnesses: torch.Tensor
    report: dict

    def replay(self, schedule, passed, *, max_bytes=512 * 1024**2):
        """Recheck the candidate and each leave-one-out witness in the table.

        This tests the supplied settings. Recompute explain to establish
        infeasibility. Verify new settings in a full independent run before use.
        """
        require(
            isinstance(schedule, Schedule)
            and _cpu(passed)
            and passed.dtype == torch.bool
            and passed.shape == (len(schedule.settings), schedule.cases),
            "invalid measurements",
        )
        n = len(self.cases)
        settings = torch.cat([self.candidate[None], self.witnesses])
        state = schedule.predict(passed, settings, max_bytes=max_bytes)
        require(
            torch.equal(self.failures, torch.where(self.required & ~state[0])[0]),
            "candidate changed",
        )
        require(
            not n
            or bool(self.required[self.cases].all())
            and not bool(state[0, self.cases].all())
            and torch.equal(state[1:, self.cases], ~torch.eye(n, dtype=torch.bool)),
            "inconsistent witness or measurement",
        )
        return state


@torch.no_grad()
def explain(
    schedule,
    passed,
    *,
    allowed=None,
    reference=None,
    focus=None,
    max_calls=512,
    max_bytes=512 * 1024**2,
):
    """Use a Boolean [runs, cases] table, one column per requirement.

    With no reference require every case and find the minimum failure count.
    With an int64 reference [variables] and a failed case number focus,
    keep every success of that reference and request just that repair.
    Optional allowed is a Boolean [variables, levels] table.
    An exhausted budget raises ValueError. No partial proof is returned.
    """
    require(
        isinstance(schedule, Schedule)
        and type(max_calls) is int
        and max_calls > 0
        and type(max_bytes) is int
        and max_bytes > 0,
        "provide a schedule and positive budgets",
    )
    runs, m = schedule.settings.shape
    n, l = schedule.cases, schedule.levels
    require(
        _cpu(passed)
        and passed.dtype == torch.bool
        and passed.shape == (runs, n)
        and (
            allowed is None
            or _cpu(allowed)
            and allowed.dtype == torch.bool
            and allowed.shape == (m, l)
            and bool(allowed.any(1).all())
        ),
        "invalid condition or allowed settings",
    )
    depth = n.bit_length() + 1
    budget = max_bytes - 128 * (passed.numel() + n * depth + m * l + min(n, max_calls) * m + 256)
    require(budget > 0, "insufficient memory for the conflict search")
    schedule.verify(passed, max_bytes=budget)
    if reference is None:
        require(focus is None, "a focus requires a reference")
        required = torch.ones(n, dtype=torch.bool)
    else:
        require(
            _cpu(reference)
            and reference.dtype == torch.long
            and reference.shape == (m,)
            and type(focus) is int
            and 0 <= focus < n,
            "a reference requires one missed case",
        )
        required = schedule.predict(passed, reference[None], max_bytes=budget)[0]
        require(
            (allowed is None or bool(allowed[torch.arange(m), reference].all()))
            and not bool(required[focus]),
            "unavailable reference or already satisfied focus",
        )
        required[focus] = True
    # Among proofs of necessity, preserve as many requested cases as
    # possible, then prefer the smallest number of reference switches.
    priority = (passed & required).long() * (m + 1)
    origin = reference if reference is not None else torch.zeros(m, dtype=torch.long)
    price = (torch.arange(l)[None] != origin[:, None]).long()
    zero = torch.zeros(runs, n, dtype=torch.long)
    calls = 0

    def trial(rows, prefer=False):
        nonlocal calls
        require(calls < max_calls, "conflict search exhausted its call budget")
        calls += 1
        use = torch.zeros(n, dtype=torch.bool)
        if rows:
            use[list(rows)] = True
        return solve(
            schedule,
            priority if prefer else zero,
            breach=(~passed) & use,
            cost=price if prefer else None,
            allowed=allowed,
            max_bytes=budget,
        )

    keys = tuple(torch.where(required & ~passed.all(0))[0].tolist())
    base = trial(keys, True)
    failures = torch.where(base.violations)[0]

    def infeasible(indices):
        return bool(indices) and bool(trial(indices).violations.any())

    def reduce_set(background, items):
        # Called only when the union conflicts. If background already
        # conflicts the new half is dispensable, including singletons.
        if infeasible(background):
            return ()
        if len(items) == 1:
            return items
        mid = len(items) // 2
        left, right = items[:mid], items[mid:]
        tail = reduce_set(background + left, right)
        head = reduce_set(background + tail, left)
        return head + tail

    conflict = reduce_set((), keys) if len(failures) else ()
    core = torch.tensor(conflict, dtype=torch.long)
    proof = []
    if conflict:
        require(focus is None or focus in conflict, "inconsistent focus")
        require(infeasible(conflict), "unable to reproduce the conflict")
        for k in conflict:
            pick = trial(tuple(j for j in conflict if k != j), True)
            require(not bool(pick.violations.any()), "nonminimal conflict")
            proof.append(pick.choice)
    witnesses = torch.stack(proof) if proof else torch.empty(0, m, dtype=torch.long)
    axes = {}
    for item in schedule.groups:
        selected = set(item.rows.tolist()).intersection(conflict)
        for j in selected:
            axes[j] = list(item.columns)
    touched = sorted({j for v in axes.values() for j in v})
    shared = [j for j in touched if sum(j in q for q in axes.values()) > 1]
    report = dict(
        status="conflict" if conflict else "feasible",
        required=int(required.sum()),
        cases=n,
        focus=focus,
        minimum_failures=len(failures),
        calls=calls,
        core=list(conflict),
        columns=touched,
        shared=shared,
        scopes=[axes[j] for j in conflict],
        full=schedule.report["full"],
    )
    result = Conflict(required, base.choice, failures, core, witnesses, report)
    view = result.replay(schedule, passed, max_bytes=budget)
    report["remaining"] = (~view[1:] & required).sum(1).tolist()
    report["switches"] = (witnesses != origin).sum(1).tolist()
    return result
