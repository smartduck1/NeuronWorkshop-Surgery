"""Trace losses through ordered probes, with optional paired counterfactual replays.

Each stage predicts the same observable in a task-defined integer vocabulary.
Pass -1 for an unavailable or indeterminate measurement, never for a confident
mistake. The final stage must be scored. A stage correlation is not causality.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import math
import torch
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Probe:
    decision: torch.Tensor
    evidence: torch.Tensor
    magnitude: torch.Tensor


@torch.no_grad()
def contrast(values, decoder, *, axis=None, active=0.001, limit=0.0):
    """Measure one signed coordinate, abstaining below an activity or evidence floor.

    decoder[feature,attribute] maps a sensor representation to signed attributes.
    axis chooses one attribute per case. Negative votes are 0 and positive votes 1.
    """
    _require(
        all(
            isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point() and finite(t)
            for t in (values, decoder)
        )
        and values.size(1) == decoder.size(0)
        and values.device == decoder.device
        and all(math.isfinite(x) and x >= 0 for x in (active, limit)),
        "invalid probe inputs",
    )
    if axis is not None:
        _require(
            axis.ndim == 1
            and len(axis) == len(values)
            and axis.device == values.device
            and axis.dtype == torch.long
            and axis.min() >= 0
            and axis.max() < decoder.size(1),
            "invalid probe axis",
        )
    else:
        _require(decoder.size(1) == 1, "select an attribute for each case")
    r = values.float() @ decoder.float()
    z = r[:, 0] if axis is None else r.gather(1, axis[:, None])[:, 0]
    power = values.float().norm(dim=1)
    _require(finite(z) and finite(power), "probe overflow")
    v = (z > 0).long().masked_fill((power <= active) | (z.abs() <= limit), -1)
    return Probe(v, z, power)


def _sequence(data, truth):
    _require(
        isinstance(data, Mapping)
        and len(data) >= 1
        and all(type(name) is str and name.strip() for name in data),
        "name each stage",
    )
    _require(
        all(
            isinstance(v, torch.Tensor)
            and v.shape == truth.shape
            and v.dtype == torch.long
            and v.device == truth.device
            and v.min() >= -1
            for v in data.values()
        ),
        "unaligned integer stages",
    )
    states = torch.stack(list(data.values()), -1)
    _require((states[:, -1] >= 0).all(), "final evaluation needs a decision for every row")
    return states


def _list(mask):
    return mask.nonzero().flatten().tolist()


def cascade(truth, reference, proposal, *, ids=None, replays=None):
    """Group wins/losses by first difference and last reliable boundary.

    replays optionally maps each probe name to a pair of final decisions. In
    order, they are the edited run given the reference signal, and the reference
    run given the edited signal. The caller must intervene at that site only.
    """
    _require(
        isinstance(truth, torch.Tensor)
        and truth.ndim == 1
        and len(truth) > 0
        and truth.dtype == torch.long
        and truth.min() >= 0,
        "integer truth required",
    )
    a = _sequence(reference, truth)
    b = _sequence(proposal, truth)
    _require(list(reference) == list(proposal), "stage order changed")
    names = list(reference)
    cases = list(range(len(truth))) if ids is None else list(ids)
    _require(
        len(cases) == len(truth)
        and all(type(k) in (str, int) for k in cases)
        and len(set(cases)) == len(cases),
        "require stable unique case IDs",
    )
    ok = a == truth[:, None]
    good = b == truth[:, None]
    lost = ok[:, -1] & ~good[:, -1]
    won = ~ok[:, -1] & good[:, -1]
    changed = a != b
    first = changed & changed.long().cumsum(1).eq(1)
    # The final bad run can include an inactive probe. Mark that condition
    # explicitly and do not interpret it as a confident wrong representation.
    wrong = ~good
    final_run = (wrong.flip(1).long().cumprod(1) > 0).flip(1)
    last_fault = final_run & final_run.long().cumsum(1).eq(1)

    def keys(v):
        return [cases[i] for i in _list(v)]

    rows = []
    interventions = {} if replays is None else replays
    _require(
        isinstance(interventions, Mapping) and not set(interventions) - set(names[:-1]),
        "invalid intervention sites",
    )
    for i, name in enumerate(names):
        item = dict(
            stage=name,
            old_correct=int(ok[:, i].sum()),
            correct=int(good[:, i].sum()),
            inactive=int((b[:, i] < 0).sum()),
            changed=int(changed[:, i].sum()),
            earlier_losses=keys(first[:, i] & lost),
            earlier_wins=keys(first[:, i] & won),
            final_error_start=keys(last_fault[:, i] & lost),
        )
        if i:
            item.update(
                recovered=int((~good[:, i - 1] & good[:, i]).sum()),
                broke=int((good[:, i - 1] & ~good[:, i]).sum()),
            )
        if name in interventions:
            data = interventions[name]
            _require(isinstance(data, (tuple, list)) and len(data) == 2, "need paired swaps")
            x, y = (
                _sequence(dict(fwd=data[0]), truth)[:, 0],
                _sequence(dict(rev=data[1]), truth)[:, 0],
            )
            rescue = (x == truth) & lost
            transfer = (y != truth) & lost
            recreate = (y == truth) & won
            revert = (x != truth) & won
            item["swaps"] = dict(
                rescue=keys(rescue),
                transfer=keys(transfer),
                both=keys(rescue & transfer),
                reproduce_gain=keys(recreate & revert),
                new_harm=keys((x != truth) & good[:, -1]),
                reverse_harm=keys((y != truth) & ok[:, -1] & ~lost),
            )
        rows.append(item)
    return dict(
        total=len(truth),
        prior=int(ok[:, -1].sum()),
        current=int(good[:, -1].sum()),
        changed=int(changed[:, -1].sum()),
        wins=keys(won),
        losses=keys(lost),
        stages=rows,
    )


@torch.no_grad()
def case_drift(left, right, *, atol=0.0, rtol=0.0):
    """Find the earliest numerical disagreement per case, independent of discrete probes."""
    _require(
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and len(left) > 0
        and list(left) == list(right)
        and all(math.isfinite(v) and v >= 0 for v in (atol, rtol)),
        "unmatched stages or tolerances",
    )
    first = None
    report = []
    for name in left:
        a, b = left[name], right[name]
        _require(
            all(
                isinstance(t, torch.Tensor) and t.ndim >= 1 and t.is_floating_point() and finite(t)
                for t in (a, b)
            )
            and a.device == b.device
            and a.shape == b.shape,
            "unmatched or nonfinite observations",
        )
        if first is None:
            first = torch.zeros(len(a), dtype=torch.bool, device=a.device)
        _require(len(a) == len(first) and a.device == first.device, "case count or device changed")
        p = a.double().reshape(len(a), -1)
        q = b.double().reshape(len(a), -1)
        diff = (p - q).abs()
        scale = torch.maximum(p.abs(), q.abs())
        _require(finite(diff) and finite(rtol * scale + atol), "overflow in difference")
        mask = (diff > rtol * scale + atol).any(1)
        report.append(
            dict(
                stage=name,
                maximum=float(diff.amax()),
                different=int(mask.sum()),
                first=_list(mask & ~first),
            )
        )
        first |= mask
    return report
