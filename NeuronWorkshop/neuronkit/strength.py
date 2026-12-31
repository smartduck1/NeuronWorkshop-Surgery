"""Select a blend on complete cases, replay it, then check an untouched split.

Run workshop.py strength FRESH_FOLDER. The bundled example is synthetic.
The optional NPZ extends the teach command's format with proposed, a second
weight of identical shape. Only a local linear layer is modified. Never
attribute this readout test to a whole network.
"""

from __future__ import annotations
from pathlib import Path
import json, math
import torch
from safetensors.torch import save
from .campaign import file_id
from .graft import Surgery
from .lesson import Panel, arrays, _save, _model, _chain, _report, _stamp
from .object_store import require, canonical
from .readout import fingerprint
from .regions import alternatives
from .systems import finite

if "." in (__package__ or ""):
    from ..wsp_tools.wsp_schedules import compare_schedules
else:
    from wsp_tools.wsp_schedules import compare_schedules


def synthetic():
    g = torch.Generator().manual_seed(279433)
    directions = torch.linalg.qr(torch.randn(16, 16, generator=g, dtype=torch.double))[0].float()
    a, b, c, d, e = directions[:5]
    y = torch.arange(240) % 4
    states = directions[y] + 0.13 * torch.randn(240, 16, generator=g)
    ok = y[:, None] == torch.arange(5)
    ok[:, 4] = y == 3
    initial = torch.stack(
        [0.46 * a + 0.76 * c, 0.83 * b, 0.51 * c, 0.81 * d + 0.06 * e, 0.83 * d - 0.32 * e]
    )
    proposed = torch.stack(
        [0.91 * a + 1.08 * b, 0.82 * b, 0.95 * c, 0.60 * d + 0.15 * e, 0.96 * d + 0.22 * e]
    )
    # Each independent case needs both of its decisions to be right.
    return Panel(
        initial, states, ok, torch.arange(len(y)) // 80, torch.arange(len(y)) // 2
    ).validate(), proposed


def load(source):
    if source is None:
        return synthetic()
    f = arrays(source, {"weight", "states", "accepted", "group", "split", "proposed"})
    target = f.pop("proposed")
    return Panel(**f).validate(), target


@torch.no_grad()
def predict(layer, states, proposed, accepted, *, group=None, margin=0.01, max_bytes=256 * 1024**2):
    """For a bias-free Linear, protect correct rows AND complete groups.

    All inputs are calibration data. Replay native arithmetic after this call.
    Returns the chosen strength and regions for rows and groups separately.
    """
    require(
        type(layer) is torch.nn.Linear
        and not layer.training
        and layer.bias is None
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and "forward" not in vars(layer),
        "expected plain bias-free eval Linear",
    )
    w = layer.weight
    require(
        isinstance(proposed, torch.Tensor)
        and proposed.shape == w.shape
        and proposed.dtype == w.dtype
        and proposed.device == w.device
        and finite(proposed)
        and finite(w)
        and isinstance(states, torch.Tensor)
        and states.ndim == 2
        and states.size(1) == w.size(1)
        and states.device == w.device
        and states.dtype == w.dtype
        and finite(states),
        "bad proposed projection or states",
    )
    require(
        type(margin) in (float, int) and math.isfinite(margin) and margin > 0,
        "use a strictly positive margin",
    )
    from .regions import Regions

    n, c = len(states), len(w)

    def vec(x, dtype):
        return (
            isinstance(x, torch.Tensor)
            and x.shape == (n,)
            and x.dtype == dtype
            and x.device == states.device
        )

    require(
        n > 0
        and c > 1
        and type(max_bytes) is int
        and max_bytes > 0
        and (group is None or vec(group, torch.long))
        and (
            vec(accepted, torch.long)
            or isinstance(accepted, torch.Tensor)
            and accepted.dtype == torch.bool
            and accepted.shape == (n, c)
            and accepted.device == states.device
        ),
        "invalid classes, groups or workspace",
    )
    # Account for both endpoint matrices plus the interval solver. Limit
    # the dense working set, retaining only compact intervals across tiles.
    # As with all previews, changing the batch geometry can change rounding.
    counts = [1] * n if accepted.dtype == torch.long else accepted.sum(1).tolist()
    parts = []
    before = []
    a = 0
    while a < n:
        b = a
        size = 0
        while b < n:
            cost = (144 * c + 1024) * counts[b] + 1024 + 16 * c
            if size + cost > max_bytes:
                break
            size += cost
            b += 1
        require(b > a, "one decision exceeds the dense workspace budget")
        old = layer(states[a:b])
        new = torch.nn.functional.linear(states[a:b], proposed)
        piece = alternatives(
            old, new, accepted[a:b], margin=margin, max_bytes=max_bytes - (b - a) * 16 * c
        )
        parts.extend(piece.ranges)
        before.extend(piece.before)
        del old, new
        a = b
    rows = Regions(tuple(range(n)), tuple(parts), tuple(before), tuple(before))
    cases = rows if group is None else rows.grouped(group.tolist())
    selection = cases.best(within=rows.protected()["ranges"])
    return selection, rows, cases


def _quality(t):
    return dict(ids=t.ids, regions=t.ranges, before=t.before, required=t.required)


def _html(report, draw):
    p = Path(__file__).with_name("strength.html")
    text = p.read_text(encoding="utf8")
    packed = json.dumps(
        dict(
            report=report,
            panel={
                **draw,
                "group": list(map(str, draw["group"])),
                "groups": {**draw["groups"], "ids": list(map(str, draw["groups"]["ids"]))},
            },
        ),
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    packed = packed.replace("<", r"\u003c").replace("&", r"\u0026").replace(">", r"\u003e")
    require(text.count("%%EVIDENCE%%") == 1, "invalid report template")
    return text.replace("%%EVIDENCE%%", packed).encode("utf8")


@torch.no_grad()
def study(panel, proposed, destination, *, margin=0.01, synthetic_data=False):
    """Seal a selection first. Never retune against its final replay in this run."""
    panel.validate()
    layer = _model(panel)
    path = Path(destination)
    allowed = panel.split != 2
    take = torch.where(allowed)[0]
    selected, singles, cases = predict(
        layer,
        panel.states[allowed],
        proposed,
        panel.accepted[allowed],
        group=panel.group[allowed],
        margin=margin,
    )
    path.mkdir(parents=True, exist_ok=False)
    choice = dict(
        protocol=1,
        input=panel.identity(),
        proposal=fingerprint(proposed),
        margin=margin,
        generated=synthetic_data,
        decision=selected,
        software=file_id(Path(__file__)),
    )
    identity = _stamp(choice)
    _save(path / "selection.json", canonical(choice))
    score = dict(
        selected=selected,
        reference=sum(cases.before),
        total=len(cases.ids),
        decisions=len(take),
        sample=synthetic_data,
        margin=margin,
        identity=identity,
        screens=["rows-1", "reverse-7", "shuffle-29"],
        repeats=2,
        exported=False,
        status="No common protected range",
        check=None,
        test=None,
        revision=None,
        restored=False,
    )
    if selected["status"] == "selected":
        amount = selected["strength"]
        trial = torch.lerp(panel.weight, proposed, amount)
        rows = torch.where((trial != panel.weight).any(1))[0]
        if len(rows):
            plan = Surgery(layer).stage("weight", 0, rows, trial[rows])
            changes = plan.changes()
            view = _chain(panel, allowed, 2)
            session = view.journal(layer, path / "weights", identity=identity)
            db = session.ledger
            check = session.sweep({"fixed": changes})["fixed"]
            score.update(check=_report(check.verdict), status="Withheld after calibration replay")
            if check.passed:
                try:
                    revision = session.confirm(
                        check, changes, notes={"plan": identity, "strength": amount}
                    )
                    score.update(revision=revision, origin=db.root_id)
                    _save(path / "timeline.json", canonical(session.timeline()))
                finally:
                    db.checkout(db.root_id)
                require(
                    db.verify() and torch.equal(layer.weight, panel.weight),
                    "replay failed to roll back",
                )
                test = _chain(panel, panel.split == 2, 2)
                before = test.baseline(layer)
                with db.view(revision) as candidate:
                    require(torch.equal(candidate.weight, trial), "changed finalist")
                    after = test.baseline(candidate)
                results = _report(compare_schedules(before, after, require_gain=False))
                score.update(test=results, status="Withheld after final replay")
                _save(
                    path / "held-out.json",
                    canonical(dict(before=before, after=after, results=results)),
                )
                if results["clear"] and (results["gains"] or results["stabilized"]):
                    _save(path / "candidate.safetensors", save({"weight": trial.contiguous()}))
                    score.update(exported=True, status="Kept after final replay")
                elif results["clear"]:
                    score.update(status="Withheld without a new final win")
            require(db.verify() and db.head_id == db.root_id, "checkpoint verification failed")
        else:
            score.update(status="Unchanged")
    require(
        torch.equal(layer.weight, panel.weight)
        and panel.identity() == choice["input"]
        and fingerprint(proposed) == choice["proposal"],
        "source or candidate drift",
    )
    score["restored"] = True
    draw = dict(
        groups=_quality(cases),
        rows=_quality(singles),
        indices=take.tolist(),
        group=panel.group[allowed].tolist(),
    )
    _save(path / "regions.json", canonical(draw))
    _save(path / "report.json", canonical(score))
    _save(path / "open.html", _html(score, draw))
    return score


def run(destination, source=None, *, margin=0.01):
    result = study(*load(source), destination, margin=margin, synthetic_data=source is None)
    print("Synthetic linear readout" if source is None else "Supplied linear readout")
    print(result["status"] + ". Original restored.")
    if result["selected"]["status"] == "selected":
        print(
            "Strength",
            round(result["selected"]["strength"], 6),
            "predicted complete groups",
            result["reference"],
            "->",
            result["selected"]["correct"],
            "of",
            result["total"],
        )
    if result["test"] is not None:
        q = result["test"]
        print(
            "Final stable decisions",
            q["before_all"],
            "->",
            q["after_all"],
            "of",
            q["cases"],
            "previously correct decisions lost",
            len(q["missing"]),
        )
    print("Open", Path(destination) / "open.html")
    return result
