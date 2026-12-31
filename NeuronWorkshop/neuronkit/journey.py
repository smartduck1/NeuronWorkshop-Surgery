"""Post-hoc diagnostics for multi-step latent predictions.

Run the model first, with no access to timestamps or expected states.
Fit or choose a decoder on training data. Then distinguish an intact
latent trajectory from a recovered last state, a changed state after
the question, and a correct answer obtained by a different route.
"""

from __future__ import annotations
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .object_store import require
from .systems import finite


@dataclass(frozen=True)
class Trace:
    decoded: torch.Tensor
    expected: torch.Tensor
    at_answer: torch.Tensor
    valid: torch.Tensor
    stable: torch.Tensor
    correct: torch.Tensor
    before: torch.Tensor
    info: dict

    def selection(self, rows):
        require(
            isinstance(rows, torch.Tensor)
            and rows.dtype == torch.bool
            and rows.shape == self.correct.shape
            and rows.device == self.correct.device
            and rows.any(),
            "bad observation mask",
        )
        return summary(
            self.decoded[rows],
            self.expected[rows],
            self.at_answer[rows],
            self.valid[rows],
            self.stable[rows],
            self.correct[rows],
            self.before[rows],
        )


def summary(codes, expected, last, valid, stable, correct, before):
    right = (codes == expected) & valid
    prefix = right.long().cumprod(1).bool()
    alive = right[:, -1]
    full = prefix[:, -1]
    end = last == expected[:, -1]
    return dict(
        total=len(right),
        events=right.size(1),
        per_step=right.sum(0).tolist(),
        intact=prefix.sum(0).tolist(),
        weak=(~valid).sum(0).tolist(),
        early=int(before.sum()),
        complete=int(full.sum()),
        recovered=int((alive & ~full).sum()),
        persisted=int(stable.sum()),
        last_correct=int(end.sum()),
        output=int(correct.sum()),
        supported=int((correct & full & stable).sum()),
        alternative=int((correct & ~alive).sum()),
        lost_after=int((alive & ~end).sum()),
        lost_at_output=int((end & ~correct).sum()),
    )


@torch.no_grad()
def observe(
    states,
    centers,
    times,
    answers,
    expected,
    correct,
    *,
    min_length=0.1,
    margin=0.1,
    max_bytes=256 * 1024**2,
):
    """Decode at each milestone and continuously from the last one to answer.

    states is [rows,time,width]. A cosine margin tie is unresolved. times
    includes the first intended completed state. answers is a row of
    response positions, one per sequence, not token IDs. Early counts
    any nontrivial state before the first time. Use only when the
    measurement protocol expects a quiet memory before the first event.
    """
    require(
        all(
            isinstance(v, torch.Tensor)
            for v in (states, centers, times, answers, expected, correct)
        )
        and states.ndim == 3
        and min(states.shape) > 0
        and states.is_floating_point()
        and all(v.device == states.device for v in (centers, times, answers, expected, correct))
        and centers.ndim == 2
        and centers.is_floating_point()
        and centers.size(1) == states.size(2)
        and len(centers) >= 2,
        "wrong trajectory or decoder",
    )
    n, t, d = states.shape
    require(
        all(v.dtype == torch.long for v in (times, answers, expected))
        and times.ndim == 2
        and times.size(0) == n
        and times.size(1) > 0
        and times.shape == expected.shape
        and answers.shape == correct.shape == (n,)
        and correct.dtype == torch.bool
        and times.min() >= 0
        and (times[:, 1:] > times[:, :-1]).all()
        and (answers >= times[:, -1]).all()
        and answers.max() < t
        and expected.min() >= 0
        and expected.max() < len(centers)
        and type(min_length) in (int, float)
        and 0 < min_length < 1.0e20
        and type(margin) in (int, float)
        and 0 <= margin <= 2,
        "bad milestones, expected classes or observations",
    )
    require(
        type(max_bytes) is int
        and max_bytes >= 8 * (n * t * (d * 4 + len(centers) + 18) + len(centers) * d * 4)
        and finite(states)
        and finite(centers),
        "trajectory exceeds budget or is nonfinite",
    )
    with torch.autocast(states.device.type, enabled=False):
        u = states.double()
        c = centers.double()
        norm = c.norm(dim=-1)
        require(finite(norm) and norm.min() > 1.0e-12, "silent centers")
        scores = F.linear(F.normalize(u, dim=-1), F.normalize(c, dim=-1))
        pair = scores.topk(2, dim=-1)
        size = u.norm(dim=-1)
        require(finite(size) and finite(scores), "excessive hidden magnitude")
        known = (pair.values[..., 0] - pair.values[..., 1] > margin) & (size >= min_length)
        label = pair.indices[..., 0].masked_fill(~known, -1)
        code = label.gather(1, times)
        last = label.gather(1, answers[:, None]).flatten()
        index = torch.arange(t, device=u.device)[None, :]
        before = ((size >= min_length) & (index < times[:, :1])).any(1)
        tail = (index >= times[:, -1:]) & (index <= answers[:, None])
        stable = (known & (label == code[:, -1:]) | ~tail).all(1)
        valid = known.gather(1, times)
        info = summary(code, expected, last, valid, stable, correct, before)
        return Trace(
            code,
            expected.detach().clone(),
            last,
            valid,
            stable,
            correct.detach().clone(),
            before,
            info,
        )
