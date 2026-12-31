"""Small-step restoration of one incoming row. Every successful earlier case is a separate constraint."""

from pathlib import Path
import json, math
import torch
from .anchor import anchor_direction, rewire_row, replace_connection
from .graft import Surgery, _require
from .gradual import _scores


def preservation(parent, proposed, trial):
    p = _scores(parent)
    b = _scores(proposed, p)
    t = _scores(trial, p)
    required = {k for k in p if p[k] or b[k]}
    current = {k for k in t if t[k]}
    return dict(
        total=len(p),
        protected=len(required),
        correct=len(current),
        lost=sorted(required - current),
        restored=sorted(k for k in current if p[k] and not b[k]),
        extra=sorted(current - required),
        complete=required <= current,
    )


@torch.no_grad()
def individual(
    proposal,
    measure,
    *,
    tensor,
    rows,
    query,
    protected,
    steps=(1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0),
    feature_limits=(None,),
    ridge=0.1,
    budget=128,
    folder=None,
):
    """Try every row in isolation against the same fixed proposal.
    Returns an inactive patch only after restoring the union of correct cases.
    Holdouts must remain outside measure. Use immutable, deterministic case IDs.
    """
    _require(
        not proposal.active and not proposal.net.training,
        "use an inactive plan and eval mode",
    )
    candidates = [
        e
        for e in proposal.edits
        if e.name == tensor and e.axis == 0 and e.old.ndim == 2
    ]
    _require(len(candidates) == 1, "expected a staged row edit")
    e = candidates[0]
    cells = list(rows)
    levels = list(steps)
    limits = list(feature_limits)
    _require(
        cells
        and len(set(cells)) == len(cells)
        and all(type(j) is int and j in e.ids.tolist() for j in cells),
        "unknown or repeated row",
    )
    _require(
        len(levels) > 1
        and levels == sorted(set(levels))
        and all(math.isfinite(f) and 0 < f <= 1 for f in levels),
        "use increasing fractions in (0,1]",
    )
    _require(limits and type(budget) is int and budget > 0, "invalid search budget")
    _require(
        isinstance(query, torch.Tensor) and query.shape == e.old[0].shape,
        "query width does not match",
    )
    dest = None if folder is None else Path(folder)
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    net = proposal.net
    base = _scores(measure(net))

    def check(p):
        with p.trial() as live:
            return _scores(measure(live), base)

    ref = check(proposal)
    _require(
        any(base[k] and not ref[k] for k in base),
        "no displaced parent cases to restore",
    )
    history = []
    options = []
    directions = []
    exhausted = False
    for k in limits:
        u, stat = anchor_direction(query, protected, feature_limit=k, ridge=ridge)
        directions.append(stat)
        for row in cells:
            idx = e.ids.tolist().index(row)
            prev = e.new[idx]
            current = ref
            for level in levels:
                w, details = rewire_row(
                    e.old[idx], e.new[idx], query.cpu(), u.cpu(), level
                )
                if torch.equal(w, prev):
                    continue
                if len(history) >= budget:
                    exhausted = True
                    break
                p = replace_connection(proposal, tensor, row, w)
                grades = check(p)
                prior_loss = sorted(j for j in current if current[j] and not grades[j])
                assessment = preservation(base, ref, grades)
                shift = protected.float() @ (w.float() - e.new[idx].float()).to(
                    protected.device
                )
                rms = float(shift.square().mean().sqrt())
                _require(math.isfinite(rms), "nonfinite drift")
                entry = dict(
                    attempt=len(history) + 1,
                    row=row,
                    features=stat["features"],
                    drive=details,
                    drift_rms=rms,
                    step_lost=prior_loss,
                    **assessment,
                )
                history.append(entry)
                if prior_loss:
                    break
                if assessment["complete"]:
                    options.append(
                        (
                            (
                                -assessment["correct"],
                                rms,
                                details["l2"],
                                entry["attempt"],
                            ),
                            entry,
                            w,
                            grades,
                        )
                    )
                    break
                current = grades
                prev = w
            if exhausted:
                break
        if exhausted:
            break
    result = None
    report = dict(
        tensor=tensor,
        base=base,
        proposal=ref,
        directions=directions,
        history=history,
        exhausted=exhausted,
        budget=budget,
        steps=levels,
        selected=None,
    )
    if options:
        _, entry, w, grades = min(options, key=lambda o: o[0])
        result = replace_connection(proposal, tensor, entry["row"], w)
        _require(check(result) == grades, "non-reproducible candidate")
        report.update(selected=entry, final=grades)
    _require(_scores(measure(net), base) == base, "rollback failed")
    report["rollback"] = True
    if dest:
        report["source_patch"] = proposal.save(dest / "proposal.safetensors")
        if result:
            report["selected_patch"] = result.save(dest / "selected.safetensors")
        with (dest / "report.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    return result, report


def demo(folder):
    """Two paths share a feature. Restoring the entire old row loses the newly learned example."""
    from torch import nn

    net = nn.Sequential(nn.Linear(3, 1, bias=False)).eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[-0.5, -0.5, 1.0]]))
    patch = Surgery(net).stage("0.weight", 0, [0], torch.tensor([[0.5, 1.0, 1.0]]))
    x = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.25],
        ]
    )
    goal = torch.tensor([False, True, True, False, True])

    def score(m):
        y = m(x).flatten() > 0
        return dict(
            zip(["restore", "new", "keep", "negative", "also new"], y.eq(goal).tolist())
        )

    candidate, r = individual(
        patch,
        score,
        tensor="0.weight",
        rows=[0],
        query=x[0],
        protected=x[1:],
        feature_limits=[1, 3],
        folder=folder,
    )
    _require(candidate is not None, "demonstration failed")
    print(
        "Parent",
        sum(r["base"].values()),
        "| proposal",
        sum(r["proposal"].values()),
        "| repaired",
        sum(r["final"].values()),
        "of",
        len(x),
    )
    print(
        "Recovered",
        r["selected"]["restored"],
        "| lost",
        r["selected"]["lost"],
        "| rollback verified",
    )
    return r
