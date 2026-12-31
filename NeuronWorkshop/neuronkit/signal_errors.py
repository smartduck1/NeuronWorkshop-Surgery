"""Match nuisance changes and true regressions over repeated runs.

Use a fixed order of canonical cases. A trial changes a factor (voice,
noise, environment, phrasing) while paired truth stays the same. Runs
repeat the same trial at different batch sizes or legal schedules.
Supply canonical semantic IDs after explicitly validating equivalents.
Changing the answer text alone never implies a gain or a loss.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require


@dataclass(frozen=True)
class Paired:
    wins: torch.Tensor
    losses: torch.Tensor
    unstable: torch.Tensor
    threatened: torch.Tensor
    replacement: torch.Tensor
    report: dict


def _label(t, shape=None):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == torch.long
        and t.device.type == "cpu"
        and t.numel()
        and (t.layout == torch.strided and (shape is None or t.shape == shape))
    )


@torch.no_grad()
def compare(previous, proposed, target, *, opposite=None, constant=None, max_bytes=512 * 1024**2):
    """Inputs have shape [conditions, repeats, items]. target is [items].

    A stable loss requires a previous success and subsequent failure on
    every repeat. A threatened item was correct on *some* previous repeat
    and fails a proposed repeat. A win requires complete success replacing
    consistent failure. Negative predictions denote ungraded outputs.
    They never count as stable failure for a positive claim. A constant
    mask marks examples expected to receive identical input across the
    nuisance intervention. Opposite labels identify direction reversals.
    """
    require(
        _label(previous)
        and previous.ndim == 3
        and _label(proposed, previous.shape)
        and type(max_bytes) is int
        and 192 * previous.numel() + 8192 <= max_bytes,
        "provide two aligned condition by repeat by item tensors",
    )
    v, r, n = previous.shape
    require(
        _label(target, (n,))
        and int(target.min()) >= 0
        and (
            opposite is None
            or (
                _label(opposite, (n,))
                and int(opposite.min()) >= 0
                and bool((target != opposite).all())
            )
        ),
        "need known targets and distinct optional alternatives",
    )
    require(
        constant is None
        or (
            isinstance(constant, torch.Tensor)
            and constant.dtype == torch.bool
            and constant.shape == (n,)
            and constant.device.type == "cpu"
            and constant.layout == torch.strided
        ),
        "need a Boolean constant mask",
    )
    old = previous == target
    new = proposed == target
    judged = (previous >= 0) & (proposed >= 0)
    complete = judged.all(1)
    loss = (old & ~new).all(1) & complete
    won = (~old & new).all(1) & complete
    unstable = (previous != previous[:, :1]).any(1) | (proposed != proposed[:, :1]).any(1)
    threatened = old.any(1) & ~new.all(1)
    same_wrong = (proposed == proposed[:, :1]).all(1) & loss
    locked = same_wrong.all(0) & (proposed[:, 0] == proposed[0, 0]).all(0)
    replacement = torch.where(locked, proposed[0, 0], -1)

    def counts(a):
        return a.long().sum(1).tolist()

    report = dict(
        conditions=v,
        repeats=r,
        items=n,
        stable_wins=counts(won),
        stable_losses=counts(loss),
        threatened=counts(threatened),
        incomplete=counts(~complete),
        unstable=counts(unstable),
        common_wins=int(won.all(0).sum()),
        common_losses=int(loss.all(0).sum()),
        identical_substitute=int(locked.sum()),
        any_threat=int(threatened.any(0).sum()),
        any_uncertain=int((~complete).any(0).sum()),
        affected_by_condition=int((proposed != proposed[:1]).any((0, 1)).sum()),
        fully_retained=bool(not threatened.any() and complete.all()),
    )
    if opposite is not None:
        reversed_ = loss & (proposed == opposite).all(1)
        report.update(
            opposite_losses=counts(reversed_),
            common_opposite=int(reversed_.all(0).sum()),
            other_identical=int((locked & (replacement != opposite)).sum()),
        )
    if constant is not None:
        # Compare matched schedules. Differences under a control mean
        # nonlocal behavior, ordering errors or genuinely different inputs.
        report.update(
            constant_cases=int(constant.sum()),
            previous_control_changes=int(((previous != previous[:1]).any((0, 1)) & constant).sum()),
            proposed_control_changes=int(((proposed != proposed[:1]).any((0, 1)) & constant).sum()),
        )
    return Paired(won, loss, unstable, threatened, replacement, report)
