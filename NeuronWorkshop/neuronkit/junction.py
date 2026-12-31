"""Audit paired visual prediction across fully crossed paths and interventions.

Supply decoded *unrestricted* responses, scored in a separate process. Encode
an unanswered or inappropriate reply as -1. Pairing controls must preserve
all contextual inputs, including system text, question wording and order.
Shortcuts based on row IDs or split-specific context invalidate a ceiling.
This code checks the supplied image and language tensors, not the absence
of other side channels. Evaluate fresh subjects after model selection.
"""

from __future__ import annotations
import torch
from .crossroads import Crossroads, ambiguity, _keys
from .object_store import require


def _check(series):
    require(
        isinstance(series, Crossroads)
        and isinstance(series.destination, torch.Tensor)
        and series.destination.ndim == 1
        and len(series.destination) % 16 == 0
        and len(series.destination) > 0,
        "expected complete temporal blocks",
    )
    n = len(series.destination)
    a = torch.arange(n)
    fields = (
        series.subject,
        series.mask,
        series.origin,
        series.destination,
        series.station,
        series.opposite,
        series.alternative,
    )
    require(
        all(
            isinstance(z, torch.Tensor)
            and z.shape == (n,)
            and z.dtype == torch.long
            and z.device.type == "cpu"
            for z in fields
        )
        and all(
            isinstance(z, torch.Tensor)
            and z.ndim == 4
            and z.shape == series.past.shape
            and len(z) == n
            and z.size(2) == z.size(3)
            and z.device.type == "cpu"
            for z in (series.past, series.present, series.future)
        )
        and isinstance(series.center, torch.Tensor)
        and series.center.shape == (n, 2)
        and series.center.device.type == "cpu"
        and series.center.dtype == torch.long,
        "bad temporal layout",
    )
    slots = torch.tensor([0, 2, 6, 8])
    mask = series.mask
    require(
        torch.equal(series.subject, a // 16)
        and torch.equal(series.origin, a % 4)
        and torch.equal(mask, (a % 16) // 4)
        and torch.equal(series.destination, series.origin ^ mask)
        and torch.equal(series.opposite, a ^ mask)
        and torch.equal(series.alternative, a ^ 12)
        and torch.equal(series.station, (slots[series.origin] + slots[series.destination]) // 2),
        "misaligned temporal identities",
    )
    loc = series.location(series.past.size(2))
    require(
        (loc >= 0).all() and torch.equal(loc @ torch.tensor([2, 1]), series.destination),
        "inconsistent endpoints",
    )
    return loc.flip(1)


def ceiling(series, prompt, *, max_bytes=1024**3):
    """Exact deterministic in-sample bounds by input and axis.

    Supply aligned token rows [clips,2,width] including actual formatting.
    Each 16-way block must ask the same two questions. Rows should be
    padded consistently. A changed prefix, extra metadata or implicit
    sample-dependent mask can leak movement information.
    """
    loc = _check(series)
    n = len(loc)
    require(
        isinstance(prompt, torch.Tensor)
        and prompt.ndim == 3
        and prompt.shape[:2] == (n, 2)
        and prompt.size(2) > 0
        and prompt.dtype == torch.long
        and prompt.device.type == "cpu"
        and type(max_bytes) is int
        and max_bytes
        >= n * 8192 + prompt.numel() * 24 + 3 * series.past.numel() * series.past.element_size(),
        "invalid prompts or audit budget",
    )
    require(
        torch.equal(prompt, prompt[::16][series.subject]), "different questions within a path block"
    )
    from hashlib import sha256

    words = [sha256(p.contiguous().numpy().tobytes()).digest() for p in prompt]
    first = _keys(series.past)
    second = _keys(series.present)
    goal = _keys(series.future)
    for i in range(n):
        require(
            first[i] == first[int(series.alternative[i])]
            and second[i] == second[int(series.opposite[i])]
            and goal[i] == first[i // 16 * 16 + int(series.destination[i])],
            "broken scene correspondence",
        )
    table = {}
    for name, observations in (
        ("language", words),
        ("first", list(zip(words, first))),
        ("second", list(zip(words, second))),
        ("sequence", list(zip(words, first, second))),
    ):
        table[name] = dict(
            joint=ambiguity(observations, series.destination),
            column=ambiguity(observations, loc[:, 0]),
            row=ambiguity(observations, loc[:, 1]),
        )
    return table


def _words(x, loc):
    require(
        isinstance(x, torch.Tensor)
        and x.shape == loc.shape
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and ((x >= -1) & (x <= 1)).all(),
        "supply two decoded sides with -1 for unknowns",
    )


def measure(series, answers, *, trial=None, operation=None):
    """Score the original or a challenge. No partial credit for missing sides.

    For 'opposite', change the first picture while holding the second
    picture fixed or interchange the forecast. For 'alternative', change
    the second picture while holding the first fixed. For 'copy', expect
    no change. A natural-response match may repeat a mistake. Report
    correctness and equality separately, including stationary controls.
    """
    loc = _check(series)
    _words(answers, loc)
    n = len(loc)
    index = torch.arange(n)
    if trial is not None:
        _words(trial, loc)
        require(operation in ("opposite", "alternative", "copy"), "unknown path intervention")
        if operation != "copy":
            index = getattr(series, operation)
        scored = trial
    else:
        require(operation is None, "missing intervention responses")
        scored = answers
    target = loc[index]
    ok = scored == target
    both = ok.all(1)

    def count(selection):
        return dict(
            n=int(selection.sum()),
            joint=int(both[selection].sum()),
            words=int(ok[selection].sum()),
            invalid=int((scored[selection] < 0).sum()),
        )

    report = count(torch.ones(n, dtype=torch.bool))
    report.update(
        families=n // 16,
        complete=int(both.reshape(-1, 16).all(1).sum()),
        mask={k: count(series.mask == k) for k in range(4)},
    )
    if trial is not None:
        changes = loc != target
        for key, pattern in (("switch", changes), ("stay", ~changes)):
            earlier = answers == loc
            same = trial == answers[index]
            report[key] = dict(
                cases=int(pattern.sum()),
                natural=int((pattern & same).sum()),
                correct=int((pattern & ok).sum()),
                both_right=int((pattern & earlier & ok).sum()),
                lost=int((pattern & earlier & ~ok).sum()),
                recovered=int((pattern & ~earlier & ok).sum()),
            )
    return report
