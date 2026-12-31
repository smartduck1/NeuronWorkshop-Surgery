"""Keep whole answers, their first divergence and their first bad token.

A forced path is a *training or diagnostic* record. It must never be
reported as a free answer. Keep the raw text and actual stop as evidence.
"""

from __future__ import annotations
from decimal import Decimal
import re
import torch
from .graft import _require
from .numbers import integer_grade
from .systems import finite


def echoes(text, expected, finish, *, separator="</think>"):
    """Return the original grade and a separate conservative repetition finding.

    A completed sequence of equal, whole integers with a specified delimiter
    is recognizable even when malformed. Never award a pass for this.
    Revisions, conflicting signs, explanations and truncations are unresolved.
    """
    _require(
        type(separator) is str
        and 0 < len(separator) <= 32
        and re.fullmatch(r"<[/]?[a-zA-Z][a-zA-Z0-9_-]*>", separator),
        "expected a tag delimiter",
    )
    raw = integer_grade(text, expected, finish)
    observation = dict(grade=raw, repetition=None, copies=0)
    if finish != "stop" or len(text) > 512 or separator not in text:
        return observation
    parts = [s.strip() for s in text.split(separator)]
    if not all(re.fullmatch("[+-]?[0-9]+", p) for p in parts):
        return observation
    values = {Decimal(p) for p in parts}
    if len(values) != 1:
        observation["repetition"] = "conflicting"
    else:
        observation.update(
            repetition="right value" if values.pop() == Decimal(expected) else "wrong value",
            copies=len(parts),
        )
    return observation


def _tokens(a, *, empty=False):
    return (
        type(a) in (list, tuple)
        and (empty or len(a) > 0)
        and all(type(t) is int and 0 <= t < 2**63 - 1 for t in a)
    )


def fork(answer, reference, *, finish, stops):
    """Identify the earliest wrong digit, missing stop, or premature ending.

    Include the observed stop *in* answer for finish='stop'. Reference
    contains content tokens only. Use finish='length' or 'error' when
    there was no observed stop. No inference from reference length.
    """
    _require(
        _tokens(answer, empty=True)
        and _tokens(reference, empty=True)
        and _tokens(stops)
        and not set(reference) & set(stops)
        and type(finish) is str
        and finish in ("length", "stop", "error")
        and not set(answer[:-1]) & set(stops)
        and (bool(answer) and answer[-1] in stops) == (finish == "stop"),
        "inconsistent tokens or ending",
    )
    n = next(
        (j for j, (a, b) in enumerate(zip(answer, reference)) if a != b),
        min(len(answer), len(reference)),
    )
    seen = answer[n] if n < len(answer) else None
    expected = reference[n] if n < len(reference) else None
    kind = (
        "unresolved"
        if seen is None
        else "complete"
        if seen in stops and expected is None
        else "short"
        if seen in stops
        else "overrun"
        if expected is None
        else "content"
    )
    return dict(prefix=n, kind=kind, actual=seen, expected=expected, finish=finish)


def force(prompts, responses, *, stops, pad, max_bytes=128 * 1024**2):
    """Pack right-padded causal input and aligned next targets, including a stop.

    The first stop is the canonical target. Use assess() to count any legal
    stop and to ignore predictions after the first divergence. Never use
    these inputs to evaluate ordinary free generation.
    """
    _require(
        _tokens(stops)
        and len(set(stops)) == len(stops)
        and _tokens([pad])
        and type(prompts) in (list, tuple)
        and type(responses) in (list, tuple)
        and len(prompts) == len(responses) > 0
        and type(max_bytes) is int
        and max_bytes > 0
        and all(
            _tokens(a) and _tokens(b, empty=True) and not set(b) & set(stops)
            for a, b in zip(prompts, responses)
        ),
        "bad forced transcript",
    )
    width = max(len(a) + len(b) for a, b in zip(prompts, responses))
    _require(
        32 * len(prompts) * width + 64 * width <= max_bytes, "forced transcript exceeds budget"
    )
    x = torch.full((len(prompts), width), pad, dtype=torch.long)
    y = torch.full_like(x, -1)
    valid = torch.zeros_like(x, dtype=torch.bool)
    for j, (p, r) in enumerate(zip(prompts, responses)):
        n = len(p) + len(r)
        x[j, :n] = torch.tensor([*p, *r], dtype=torch.long)
        y[j, len(p) - 1 : n] = torch.tensor([*r, stops[0]], dtype=torch.long)
        valid[j, :n] = True
    return x, y, valid


@torch.no_grad()
def assess(y, greedy, *, stops, margin=None):
    """Measure a forced path. Report exact sequences and exposed decisions.

    An exposed decision has an intact earlier prefix. It includes the first
    failure. Correct teacher-forced tokens after a failure are hidden, so
    they cannot turn a wrong number into a passing question.
    """
    _require(
        _tokens(stops)
        and all(
            isinstance(z, torch.Tensor)
            and z.dtype == torch.long
            and z.ndim == 2
            and min(z.shape) > 0
            and not z.is_meta
            for z in (y, greedy)
        )
        and greedy.device == y.device
        and greedy.shape == y.shape
        and y.min() >= -1
        and greedy.min() >= -1,
        "invalid forced outputs",
    )
    keep = y >= 0
    end = torch.tensor(stops, dtype=torch.long, device=y.device)
    stop = torch.isin(y, end)
    _require(
        (greedy[keep] >= 0).all()
        and (stop.sum(1) == 1).all()
        and not (stop.cumsum(1)[:, :-1].bool() & keep[:, 1:]).any()
        and not (keep[:, :-1] & ~keep[:, 1:] & ~stop[:, :-1]).any(),
        "missing decision or malformed target mask",
    )
    good = (greedy == y) | (stop & torch.isin(greedy, end))
    miss = keep & ~good
    exposed = keep & (miss.cumsum(1) == miss.long())
    first = exposed & miss
    full = ~first.any(1)
    col = first.long().argmax(1).masked_fill(full, -1)
    stats = dict(
        sequences=len(y),
        correct=int(full.sum()),
        targets=int(keep.sum()),
        exposed=int(exposed.sum()),
        conditional_correct=int((keep & good).sum()),
        content_failures=int((first & ~stop).sum()),
        stop_failures=int((first & stop).sum()),
    )
    if margin is not None:
        _require(
            isinstance(margin, torch.Tensor)
            and margin.shape == y.shape
            and margin.device == y.device
            and margin.is_floating_point()
            and finite(margin[keep]),
            "bad margins",
        )
        stats.update(
            weakest_correct=float(margin[exposed & good].min()) if (exposed & good).any() else None,
            ties=int(((margin == 0) & exposed).sum()),
        )
    return dict(
        stats=stats, full=full, first=first, column=col, exposed=exposed, hit=keep & good, stop=stop
    )
