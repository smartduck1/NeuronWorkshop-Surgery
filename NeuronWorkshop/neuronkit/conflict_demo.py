"""Explain failed combinations using measured pass flags and named scopes.

The bundled CPU example replays the two conflicting columns of decisions
from the 207 study, then adds the measured repaired choice. It never runs
Dory or constructs a checkpoint. For private measurements, pass an NPZ with
Boolean dependencies [cases, variables], Boolean passed [runs, cases] and
int64 settings [runs, variables]. Use exactly scope_grid.plan's order,
including any repeated local settings. Each case is one requirement.
"""

from __future__ import annotations
from pathlib import Path
import json
import torch
from .scope_grid import plan
from .conflicts import explain
from .object_store import require, canonical
from .lesson import arrays, _save
from .readout import fingerprint


def example(expanded=False):
    """Reconstruct one subsystem of a stored experiment using just its guards."""
    file = Path(__file__).resolve().parents[1] / "evidence/conflict.json"
    data = json.loads(file.read_bytes())
    levels = len(data["gains"])
    flags = []
    for z in data["cases"]:
        flags.append(
            [
                v and min(q) >= data["minimum"]
                for v, q in zip(z["correct"], z["ratios"], strict=True)
            ]
        )
    if expanded:
        updated = next(r for r in data["edited"] if r["batch"] == data["batch"])
        for flag, q in zip(flags, updated["ratios"], strict=True):
            flag.append(updated["both_correct"] and min(q) >= data["minimum"])
    dependencies = torch.ones(len(flags), 1, dtype=torch.bool)
    schedule = plan(dependencies, levels + int(expanded))
    return schedule, torch.tensor(flags, dtype=torch.bool).T.contiguous()


def load(source, *, max_runs=65536, max_bytes=512 * 1024**2):
    """Validate the local conditions and require exact agreement on run order."""
    require(type(max_bytes) is int and max_bytes > 0, "supply a memory limit")
    o = arrays(
        source, ("dependencies", "settings", "passed"), limit=min(max_bytes // 8, 128 * 1024**2)
    )
    settings = o["settings"]
    require(
        settings.dtype == torch.long and settings.ndim == 2 and settings.min() >= 0,
        "invalid settings",
    )
    l = int(settings.max()) + 1
    require(l >= 2, "supply at least two measured levels")
    g = plan(o["dependencies"], l, max_runs=max_runs, max_bytes=max_bytes // 2)
    require(torch.equal(g.settings, settings), "use the exact scope_grid.plan schedule and order")
    flags = o["passed"]
    require(
        flags.dtype == torch.bool and flags.shape == (len(settings), g.cases),
        "expected a Boolean grid",
    )
    g.verify(flags, max_bytes=max_bytes // 2)
    return g, flags


def diagnose(schedule, passed, *, max_calls=512, max_bytes=512 * 1024**2):
    """Get a measured proof. Zero-based witness row i omits core member i."""
    answer = explain(schedule, passed, max_calls=max_calls, max_bytes=max_bytes)
    table = answer.replay(schedule, passed, max_bytes=max_bytes)
    return dict(
        summary=answer.report,
        proposal=answer.candidate.tolist(),
        failures=answer.failures.tolist(),
        leave_one_out=answer.witnesses.tolist(),
        core_passes=table[1:, answer.cases].tolist(),
        total_passed=table.sum(1).tolist(),
        settings_id=fingerprint(schedule.settings),
        passed_id=fingerprint(passed),
        dependencies_id=[
            dict(columns=list(r.columns), cases=r.rows.tolist()) for r in schedule.groups
        ],
    )


def run(folder, source=None, *, max_calls=512):
    """Create an exclusive record. A conflict is a valid diagnostic result."""
    g, flags = example() if source is None else load(source)
    report = dict(
        origin="two measured requirements" if source is None else "supplied",
        observed=diagnose(g, flags, max_calls=max_calls),
    )
    if source is None:
        reference = report["observed"]
        revised = diagnose(*example(True), max_calls=max_calls)
        require(
            len(reference["summary"]["core"]) == 2 and not revised["failures"],
            "check example integrity",
        )
        report.update(expanded=revised)
    d = Path(folder)
    d.mkdir()
    _save(d / "report.json", canonical(report))
    u = report["observed"]["summary"]
    print(
        "Observed", u["status"], "| minimum failures", u["minimum_failures"], "| calls", u["calls"]
    )
    if u["core"]:
        print("Conflict", u["core"][:16], "| shared variables", u["shared"][:16])
    if source is None:
        print(
            "With measured new direction",
            revised["summary"]["status"],
            "| setting",
            revised["proposal"],
        )
    return report
