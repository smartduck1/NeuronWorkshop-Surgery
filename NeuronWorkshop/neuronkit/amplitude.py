"""Trace continuous gate strength across two schedules for the same items.

Input traces are *measured* activity after eligibility masking. A direct
amplitude change is different from turning another channel on or off.
Compare through the last valid token only. A time ordering and correlation
are clues, not causal proof. Use a reciprocal intervention at the observed
disagreement, with separate matched shams, before attributing a decision.
"""

from __future__ import annotations
import math
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch import nn
from .object_store import require
from .systems import finite


def _cpu(t):
    return (
        isinstance(t, torch.Tensor)
        and t.numel()
        and t.layout == torch.strided
        and t.device.type == "cpu"
    )


def _valid(v):
    return (
        _cpu(v)
        and v.is_floating_point()
        and v.ndim == 3
        and finite(v)
        and bool(((v >= 0.0) & (v <= 1.0)).all())
    )


def _first(t):
    p = t.to(torch.long).argmax(1)
    return torch.where(t.any(1), p, -1)


@dataclass(frozen=True)
class Trace:
    event: torch.Tensor
    onoff: torch.Tensor
    magnitude: torch.Tensor
    mask: torch.Tensor
    maximum: torch.Tensor
    report: dict


@torch.no_grad()
def trace(earlier, later, last, *, tolerance=0.0, states=None, max_bytes=512 * 1024**2):
    """Use [items, steps, channels] in one canonical input order. last is inclusive.

    Optional states is a pair of int64 [items, steps] discrete downstream
    state IDs in the same order. The first changed gate is reported even
    if the peak gate, firing count and after-threshold category agree.
    """
    require(
        _cpu(earlier)
        and _cpu(later)
        and earlier.shape == later.shape
        and earlier.dtype == later.dtype
        and earlier.ndim == 3
        and type(max_bytes) is int
        and max_bytes >= 128 * earlier.numel() + 4096
        and _valid(earlier)
        and _valid(later)
        and type(tolerance) in (int, float)
        and math.isfinite(tolerance)
        and 0.0 <= tolerance < 1.0,
        "invalid gate trace or budget",
    )
    n, m, k = earlier.shape
    require(
        _cpu(last)
        and last.shape == (n,)
        and last.dtype == torch.long
        and int(last.min()) >= 0
        and int(last.max()) < m,
        "supply an inclusive last step per example",
    )
    valid = torch.arange(m)[None, :] <= last[:, None]
    support = ((earlier > 0.0) != (later > 0.0)) & valid[..., None]
    magnitude = (earlier.double() - later.double()).abs() * valid.unsqueeze(-1)
    # Tolerance never masks a new or lost positive channel.
    changed = (magnitude > tolerance) | support
    any_change = changed.any(-1)
    both = support.any(-1)
    only = any_change.any(1) & ~both.any(1)
    peak = magnitude.amax((1, 2))
    event = _first(any_change)
    info = dict(
        items=n,
        steps=int(valid.sum()),
        different=int((event >= 0).sum()),
        affected_values=int(changed.sum()),
        switch=int(both.any(1).sum()),
        amplitude_only=int(only.sum()),
        largest=float(peak.max()),
    )
    if states is not None:
        require(
            isinstance(states, (tuple, list))
            and len(states) == 2
            and all(_cpu(t) and t.dtype == torch.long and t.shape == (n, m) for t in states),
            "states must be two matching int64 traces",
        )
        shifted = _first((states[0] != states[1]) & valid)
        reached = shifted >= 0
        precedes = (event >= 0) & (event <= shifted)
        info.update(
            different_states=int(reached.sum()),
            state_after_signal=int((reached & precedes).sum()),
            state_after_amplitude=int((reached & precedes & only).sum()),
            state_unexplained=int((reached & ~precedes).sum()),
        )
    return Trace(event, _first(both), _first(any_change & ~both), changed, peak, info)


@dataclass
class Playback:
    rows: int = 0
    steps: int = 0
    calls: int = 0
    replacements: int = 0
    complete: bool = False


@contextmanager
def exchange(
    probe, reference, donor, mask, *, order=None, same_support=True, max_bytes=512 * 1024**2
):
    """Replay exactly selected entries at an eval-only Identity probe.

    Stream complete [batch, chunk, channels] rectangles in order, with no
    shuffling inside a sequence, skipping, padding changes or beam forks.
    Reference values must match the receiving forward exactly, even across
    different chunk schedules. A mismatched forward raises immediately.
    Use only for causal tests on matching examples. Restore all model and
    cache state before another experiment. Use the recipient as donor for
    a sham. No changes to the caller's tensors or model parameters.
    """
    require(
        type(probe) is nn.Identity
        and not probe.training
        and not probe._forward_hooks
        and not probe._forward_pre_hooks
        and "forward" not in vars(probe),
        "need an exclusive Identity probe",
    )
    require(
        type(same_support) is bool
        and _cpu(reference)
        and _cpu(donor)
        and _cpu(mask)
        and reference.shape == donor.shape == mask.shape
        and mask.dtype == torch.bool
        and reference.dtype == donor.dtype
        and type(max_bytes) is int
        and max_bytes >= 64 * reference.numel() + 4096
        and _valid(reference)
        and _valid(donor),
        "invalid event interchange",
    )
    require(
        not same_support or not bool((((reference > 0.0) != (donor > 0.0)) & mask).any()),
        "a channel would switch state",
    )
    n, m, d = mask.shape
    if order is None:
        order = torch.arange(n)
    require(
        _cpu(order)
        and order.dtype == torch.long
        and order.shape == (n,)
        and torch.equal(order.sort().values, torch.arange(n)),
        "need a complete item permutation",
    )
    original = reference[order]
    source = donor[order]
    selected = mask[order]
    receipt = Playback()
    rows = steps = width = 0

    def replace(module, args, value):
        nonlocal rows, steps, width
        require(
            not torch.is_grad_enabled()
            and isinstance(value, torch.Tensor)
            and value.ndim == 3
            and value.numel()
            and value.size(-1) == d
            and value.dtype == original.dtype
            and not value.requires_grad,
            "expected evaluation without gradients",
        )
        b, t, _ = value.shape
        if steps == 0:
            width = b
        require(
            b == width and rows + b <= n and steps + t <= m,
            "duplicate or overlapping trial segments",
        )
        q = slice(rows, rows + b)
        r = slice(steps, steps + t)
        base = original[q, r].to(value.device, copy=True)
        require(
            torch.equal(value, base) and torch.equal(value.signbit(), base.signbit()),
            "changed receiving activity",
        )
        here = selected[q, r]
        receipt.replacements += int(here.sum())
        new = torch.where(here.to(value.device), source[q, r].to(value.device), value)
        steps += t
        if steps == m:
            rows += b
            steps = 0
        receipt.rows, receipt.steps = rows, steps
        receipt.calls += 1
        return new

    with probe.register_forward_hook(replace):
        yield receipt
    require(
        rows == n and not steps and receipt.replacements == int(selected.sum()),
        "incomplete event interchange",
    )
    receipt.complete = True
