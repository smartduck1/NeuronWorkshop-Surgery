"""Locate newly discovered regressions along a previously saved path."""

from pathlib import Path
import json
import torch
from .audit import audit
from .gradual import _scores
from .graft import Surgery, _require


@torch.no_grad()
def replay_steps(model, directory, measure, *, output=None):
    """Evaluate every accepted checkpoint on new examples without changing the original ledger."""
    directory = Path(directory)
    audit(directory)
    _require(not model.training, "use eval mode")
    report = json.loads((directory / "report.json").read_bytes())
    base = _scores(measure(model))
    previous = base.copy()
    first = {}
    timeline = []
    for row in report["attempts"]:
        if not row["accepted"]:
            continue
        step = Surgery.load(model, directory / row["file"])
        with step.trial() as temp:
            after = _scores(measure(temp), base)
        losses = sorted(k for k in base if previous[k] and not after[k])
        wins = sorted(k for k in base if not previous[k] and after[k])
        for k in losses:
            first.setdefault(k, row["id"])
        timeline.append(
            dict(
                id=row["id"],
                parent=row["parent"],
                group=row["group"],
                level=row["level"],
                lost=losses,
                won=wins,
                correct=sum(after.values()),
            )
        )
        previous = after
    _require(base == _scores(measure(model), base), "baseline did not reproduce")
    result = dict(
        baseline=base,
        final=previous,
        timeline=timeline,
        first_loss=first,
        net_lost=sorted(k for k in base if base[k] and not previous[k]),
        net_won=sorted(k for k in base if not base[k] and previous[k]),
        rollback=True,
    )
    if output:
        with Path(output).open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result
