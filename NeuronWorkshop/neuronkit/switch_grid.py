"""Check whether a response uses both inputs in a balanced two-by-two test.

Use two alternatives of one signal and two instructions, each paired
with both alternatives. A valid switch has identical outputs along each
diagonal, with different diagonals. That pattern rules out dependence on
just one of the crossed inputs for this panel. It can still be wrong.
Measure the internal pattern, target identities, repeats and independent
controls separately. Never infer a particular mechanism from outputs alone.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require
from .scope_grid import _cpu
from .systems import finite
from .readout import fingerprint


def _raw(x):
    shape = x.shape
    return (
        x.contiguous()
        .reshape(-1)
        .clone(memory_format=torch.contiguous_format)
        .view(torch.uint8)
        .reshape(*shape[:-1], -1)
    )


@torch.no_grad()
def verify_inputs(inputs, roles, *, max_bytes=512 * 1024**2):
    """Check [conditions, boards, 2 instructions, 2 signals, features] on CPU.

    Mark each feature with int64 role 0 for a fixed part of the scene, 1
    for the signal, or 2 for the instruction. Scenes must stay fixed across
    conditions. Signals can change across conditions but must be identical
    under both instructions. Instruction codes are shared across all scenes.
    Use on pre-encoding inputs or on disjoint slots before any mixing.
    """
    require(
        _cpu(inputs)
        and inputs.ndim == 5
        and tuple(inputs.shape[2:4]) == (2, 2)
        and inputs.is_floating_point()
        and _cpu(roles)
        and roles.dtype == torch.long
        and roles.shape == (inputs.size(-1),)
        and type(max_bytes) is int
        and max_bytes >= 8192 + inputs.numel() * 8 * inputs.element_size()
        and set(roles.unique().tolist()) == {0, 1, 2}
        and finite(inputs),
        "invalid or oversized factorial inputs",
    )
    scene = _raw(inputs[..., roles == 0])
    require(torch.equal(scene, scene[:1, :, :1, :1].expand_as(scene)), "the shared scene changed")
    del scene
    signal = _raw(inputs[..., roles == 1])
    require(torch.equal(signal[:, :, 0], signal[:, :, 1]), "signal changed with instruction")
    a = signal[:, :, 0]
    require(bool((a[:, :, 0] != a[:, :, 1]).any(-1).all()), "identical signal alternatives")
    distinct = (a != a[:1]).any(-1)
    del signal, a
    instruction = _raw(inputs[..., roles == 2])
    require(
        torch.equal(instruction, instruction[:1, :1, :, :1].expand_as(instruction))
        and not torch.equal(instruction[0, 0, 0, 0], instruction[0, 0, 1, 0]),
        "invalid instruction alternatives",
    )
    return dict(
        boards=inputs.size(1),
        conditions=len(inputs),
        widths=[int((roles == i).sum()) for i in range(3)],
        changed_signals_vs_first=distinct.sum((1, 2)).tolist(),
    )


@dataclass(frozen=True)
class Observations:
    switched: torch.Tensor
    grounded: torch.Tensor
    consistent: torch.Tensor
    complete: torch.Tensor
    report: dict
    identity: str


def _labels(t, shape):
    return _cpu(t) and t.shape == shape and t.dtype == torch.long and int(t.min()) >= -1


@torch.no_grad()
def review(
    answers,
    labels,
    *,
    ids=None,
    plain=None,
    lookup=None,
    lookup_labels=None,
    max_bytes=512 * 1024**2,
):
    """Audit [conditions, repeats, boards, 2 instructions, 2 signals].

    labels [boards,2] gives the required diagonal and off-diagonal IDs.
    Optional plain and lookup are [conditions,repeats,boards,2] with
    plain matching the first instruction. lookup_labels [boards,2] gives
    the reciprocal answers. Use -1 for a missing response, never a target.
    The complete mask requires all provided controls to be correct.
    Supply stable int64 board ids when multiple orders share target labels.
    """
    require(
        _cpu(answers)
        and answers.ndim == 5
        and tuple(answers.shape[-2:]) == (2, 2)
        and _labels(answers, answers.shape)
        and type(max_bytes) is int
        and max_bytes > 128 * answers.numel() + 8192,
        "invalid answer grid or memory limit",
    )
    v, r, n = answers.shape[:3]
    shape = (v, r, n, 2)

    def targets(y):
        return _labels(y, (n, 2)) and int(y.min()) >= 0 and bool((y[:, 0] != y[:, 1]).all())

    require(
        targets(labels)
        and (plain is None or _labels(plain, shape))
        and (
            (lookup is None and lookup_labels is None)
            or (_labels(lookup, shape) and targets(lookup_labels))
        ),
        "invalid targets or control outputs",
    )
    require(
        ids is None or (_labels(ids, (n,)) and int(ids.min()) >= 0 and len(ids.unique()) == n),
        "supply unique nonnegative board identities",
    )
    identity = fingerprint(labels, lookup_labels, ids, torch.tensor([plain is not None]))
    a, b = answers.unbind(-2)
    known = (answers >= 0).all((-1, -2))
    distinct = a[..., 0] != a[..., 1]
    switched = known & distinct & (a == b.flip(-1)).all(-1)
    right = switched & (a == labels).all(-1)
    reversed_ = switched & (a == labels.flip(-1)).all(-1)
    equal_commands = (a == b).all(-1)
    equal_signals = (answers[..., 0] == answers[..., 1]).all(-1)
    constant = known & equal_commands & equal_signals
    signal_only = known & equal_commands & ~equal_signals
    instruction_only = known & equal_signals & ~equal_commands
    partial = known & ~equal_signals & ~equal_commands & ~switched
    consistent = switched.clone()
    complete = right.clone()
    rows = dict(
        ungraded=~known,
        constant=constant,
        signal_only=signal_only,
        instruction_only=instruction_only,
        partial=partial,
        switched=switched,
        grounded=right,
        reversed=reversed_,
        other_switch=switched & ~right & ~reversed_,
    )
    if plain is not None:
        consistent &= (plain == a).all(-1)
        complete &= consistent
        rows.update(same_without_cue=consistent, correct_without_cue=(plain == labels).all(-1))
    if lookup is not None:
        found = (lookup == lookup_labels).all(-1)
        complete &= found
        rows.update(
            reciprocal=found,
            mistaken_with_good_lookup=consistent & ~right & found,
            correct_with_bad_lookup=consistent & right & ~found,
        )
    rows["complete"] = complete
    totals = {name: x.sum(2).tolist() for name, x in rows.items()}
    common = {name: int(x.all((0, 1)).sum()) for name, x in rows.items()}
    stable = (answers == answers[:1, :1]).all((0, 1, 3, 4))
    stats = dict(
        boards=n,
        conditions=v,
        repeats=r,
        per_run=totals,
        every=common,
        stable_switch=int((stable & switched.all((0, 1))).sum()),
        stable_wrong_switch=int((stable & (switched & ~right).all((0, 1))).sum()),
        any_grounded=int(right.any((0, 1)).sum()),
        any_complete=int(complete.any((0, 1)).sum()),
    )
    return Observations(switched, right, consistent, complete, stats, identity)


def compare(previous, proposed):
    """Compare aligned observations. A win requires every new schedule.

    A loss here is conservative. It includes a previous success on any
    schedule and failure on any new schedule. Separate stable losses too.
    """
    require(
        isinstance(previous, Observations)
        and isinstance(proposed, Observations)
        and previous.identity == proposed.identity
        and previous.complete.shape == proposed.complete.shape,
        "expected two matched panels",
    )
    record = {}
    for name in ("switched", "grounded", "consistent", "complete"):
        p = getattr(previous, name)
        q = getattr(proposed, name)
        past = p.any((0, 1))
        now = q.all((0, 1))
        record[name] = dict(
            earlier_any=int(past.sum()),
            new_all=int(now.sum()),
            retained=int((past & now).sum()),
            threatened=int((past & ~now).sum()),
            reliable_gain=int((~past & now).sum()),
            stable_loss=int((p.all((0, 1)) & ~q.any((0, 1))).sum()),
        )
    return record
