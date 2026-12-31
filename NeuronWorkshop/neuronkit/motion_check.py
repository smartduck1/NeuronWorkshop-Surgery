"""Require a motion hypothesis to explain the observed innovation.

A single action can match high-level appearance even across cuts. Test
its predicted change directly, both forward and in reverse, using the same
operator and its adjoint. A candidate can explain the whole camera or a
local contrast subject. The local test permits an additive background.
Confidence bounds are empirical. Measure unseen cuts and motion.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from .anticipate import Anticipate, _level
from .bilateral import Transition
from .object_store import require


def _match(a, b):
    # Normalized signed agreement. A repeated observation has no change
    # to explain and cannot pass this test.
    area = (a.square() + b.square()).sum((-2, -1))
    return (2.0 * (a * b).sum((-2, -1)) / area.clamp_min(1.0e-20)).clamp(-1.0, 1.0)


class Consistent(Anticipate):
    """Anticipate with a falsification step on the winning hypothesis.

    The check at .assessment returns two columns. The first uses all
    features and the second suppresses background. The best of these
    gets multiplied into the motion drive. Optional local_limit is an
    increasing pair of median/RMS residual thresholds. The local branch
    requires a quiet majority. Global matches can still pass. In that
    mode use a separately calibrated global agreement threshold.
    Use .accepted to tap or
    intervene on the verified action, before the final transport.
    """

    def __init__(
        self, bank, *, agreement=(0.55, 0.8), global_fit=None, local_limit=None, **options
    ):
        require(
            type(bank) is Transition
            and type(agreement) in (tuple, list)
            and len(agreement) == 2
            and all(type(k) in (int, float) and math.isfinite(k) for k in agreement)
            and 0 <= agreement[0] < agreement[1] <= 1,
            "expected isometries and valid consistency band",
        )
        super().__init__(bank, **options)
        limits = self.levels.new_tensor(agreement)
        require(limits[0] < limits[1], "indistinct verification limits")
        self.register_buffer("agreement", limits)
        values = [
            agreement if global_fit is None else global_fit,
            (0.5, 1.0) if local_limit is None else local_limit,
        ]
        require(
            all(
                type(p) in (tuple, list)
                and len(p) == 2
                and all(type(t) in (int, float) for t in p)
                and 0 <= p[0] < p[1] <= 1.0
                for p in values
            ),
            "invalid global match or stability thresholds",
        )
        extra = self.levels.new_tensor(values)
        require((extra[:, 0] < extra[:, 1]).all(), "indistinct stability thresholds")
        self.register_buffer("extra", extra)
        self.local_limit = local_limit is not None
        self.stability = nn.Identity()
        self.assessment = nn.Identity()
        self.accepted = nn.Identity()
        self.eval()

    def explain(self, past, current, slot, *, max_bytes=256 * 1024**2):
        """Test a row-aligned vector of zero-based action indices."""
        self._check(past, current, max_bytes)
        require(
            isinstance(slot, torch.Tensor)
            and slot.shape == (len(past),)
            and slot.device == past.device
            and slot.dtype == torch.long,
            "invalid action indices",
        )
        require(
            bool(((slot >= 0) & (slot < len(self.bank.left))).all()),
            "action index outside motion bank",
        )
        with torch.autocast(current.device.type, enabled=False):
            a = self.bank.left.index_select(0, slot)
            b = self.bank.right.index_select(0, slot)
            change = current - past

            def quality(x, y):
                forward = a @ x @ b - x
                backward = y - a.mT @ y @ b.mT
                return torch.minimum(_match(change, forward), _match(change, backward))

            overall = quality(past, current)
            focus = self.contrast(torch.cat((past, current), dim=0)).chunk(2, 0)
            local = quality(*focus)
            return self.assessment(torch.stack((overall, local), dim=1))

    def decide(self, past, current, *, max_bytes=256 * 1024**2):
        scores = self.compare(past, current, max_bytes=max_bytes)
        proposal = self.choose(scores)
        evidence = self.explain(past, current, scores[:, 1:].argmax(1), max_bytes=max_bytes)
        whole = _level(evidence[:, :1], self.extra[0])
        local = _level(evidence[:, 1:], self.agreement)
        if self.local_limit:
            motion = (current - past).norm(dim=2)
            baseline = motion.square().mean(1, keepdim=True).sqrt().clamp_min(1.0e-20)
            residual = self.stability(motion.median(1, keepdim=True).values / baseline)
            local = local * (1.0 - _level(residual, self.extra[1]))
        gate = torch.maximum(whole, local)
        return self.accepted(proposal * gate)

    def forward(self, past, current, *, max_bytes=256 * 1024**2):
        rates = self.decide(past, current, max_bytes=max_bytes)
        return self.project(past, current, rates, max_bytes=max_bytes)
