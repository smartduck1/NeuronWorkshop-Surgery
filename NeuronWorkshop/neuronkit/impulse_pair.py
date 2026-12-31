"""Test a proposed displacement against the *change* in a pair of latents.

Use the signed projection of background-subtracted appearance onto the
temporal difference to split each changed site into evidence of departure
and arrival. Compare them with the learned operators. A textured static
site contributes zero votes. Simultaneous changes in lighting, occlusion,
overlap and unrelated but similar-looking objects can invalidate the
decomposition. Use independent swaps, static scenes and changes of view.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .anticipate import Anticipate, _level
from .continuity import Tracked
from .object_store import require


@dataclass(frozen=True)
class Split:
    exit: torch.Tensor
    entry: torch.Tensor
    locality: torch.Tensor

    def agreement(self, bank):
        """Score directed alignment using the sum of both input energies."""
        x, y = self.exit, self.entry
        cost = (x.square() + y.square()).sum((-2, -1)).clamp_min(1.0e-20)
        z = bank.left @ x[:, None] @ bank.right
        return (2.0 * (z * y[:, None]).sum((-2, -1)) / cost[:, None]).clamp(-1.0, 1.0)


def _settings(steepness, noise):
    return all(type(x) in (int, float) and math.isfinite(x) for x in [steepness, noise]) and (
        0.01 <= steepness <= 100.0 and 0.0 <= noise <= 100.0
    )


def split(first, second, *, motion, steepness=1.5, noise=1.5, max_bytes=256 * 1024**2):
    """Separate signed changes in float32. No pixels or labels needed.

    A hard assignment on pure departures would weight them 1 and
    arrivals 0. Use a soft split with optional median noise shrinkage.
    Locality is one minus the ratio of median to RMS site change.
    Silence has zero locality. Inputs must be finite sensor states.
    """
    require(
        isinstance(motion, Anticipate) and _settings(steepness, noise),
        "invalid movement or decomposition settings",
    )
    motion._check(first, second, max_bytes)
    with torch.autocast(first.device.type, enabled=False):
        x, y = motion.contrast(torch.cat((first, second))).chunk(2)
        d = second - first
        mass = d.square().sum(-1, keepdim=True)
        floor = mass.median(1, keepdim=True).values
        acc = mass.mean(1, keepdim=True)
        local = (1.0 - (floor / acc.clamp_min(1.0e-20)).sqrt()).clamp(0.0, 1.0)
        local = torch.where(acc > 1.0e-20, local, 0.0)[:, 0]
        denominator = mass.clamp_min(1.0e-20)
        orientation = (d * (x + y)).sum(-1, keepdim=True) / denominator
        ownership = (0.5 - 0.5 * steepness * orientation).clamp(0.0, 1.0)
        amount = d * (1.0 - noise * floor / denominator).clamp(0.0, 1.0)
        return Split(-ownership * amount, (1.0 - ownership) * amount, local)


class Confirmed(Tracked):
    """Corroborate a motion with signed transport and an independent reader.

    The original reader still has to accept the indicated subject. A
    second learned descriptor can veto a strong original candidate.
    A weaker original match must pass a higher appearance threshold and
    a compatible, localized transport test. The stationary response
    cannot be replaced by a vote from a different motion direction.

    All confidence levels come from calibration. Recheck every normal
    and negative control in the new domain, including cuts with texture.
    Hook .proposed for the unaugmented motion, .rescue for additional
    drive, .accepted for all approved motion before the original reader,
    and .identified for the final directed movement. The same displacement
    bank is used both for verification and for prediction. Optional
    travel_lower comes from transport_bound.calibrate and limits only
    the increment above an already approved drive. Supply background as
    a pair of median/RMS innovation thresholds when the new witness
    was calibrated on quiet backgrounds. The old decision regains control
    above the second level. Use independent jitter and replacement tests.
    """

    def __init__(
        self,
        bank,
        reader,
        witness,
        *,
        fit_change=(0.4, 0.5),
        lead_change=(0.08, 0.12),
        focus=(0.72, 0.84),
        veto=(0.0, 1.0),
        steepness=1.0,
        noise=1.5,
        travel_lower=None,
        background=None,
        **opts,
    ):
        from .continuity import Fidelity

        super().__init__(bank, reader, **opts)
        require(
            isinstance(witness, Fidelity)
            and not witness.training
            and not set(witness.modules()).intersection(self.modules())
            and witness.center.device == self.levels.device
            and witness.representation.metrics.size(1) == self.shape[1]
            and _settings(steepness, noise),
            "bad or shared continuity witness",
        )
        bands = [fit_change, lead_change, focus, veto]
        require(
            all(
                type(b) in (list, tuple)
                and len(b) == 2
                and all(type(v) in (float, int) and math.isfinite(v) for v in b)
                and b[0] < b[1]
                for b in bands
            )
            and 0.0 < fit_change[0]
            and fit_change[1] <= 1.0
            and 0.0 <= lead_change[0]
            and lead_change[1] <= 2.0
            and 0.0 <= focus[0]
            and focus[1] <= 1.0
            and veto[1] <= float(witness.band[0]),
            "inconsistent confidence thresholds",
        )
        levels = self.levels.new_tensor(bands)
        require(
            torch.isfinite(levels).all() and (levels[:, 0] < levels[:, 1]).all(),
            "unrepresentable confidence bounds",
        )
        from .transport_bound import Limit

        self.limit = None if travel_lower is None else Limit(travel_lower).to(self.levels.device)
        if background is None:
            self.background = None
        else:
            require(
                isinstance(background, (tuple, list))
                and len(background) == 2
                and all(type(v) in (float, int) and math.isfinite(v) for v in background)
                and 0.0 <= background[0] < background[1] <= 1.0,
                "invalid background range",
            )
            band = self.levels.new_tensor(background)
            require(band[0] < band[1], "indistinct background levels")
            self.register_buffer("background", band)
        self.scope = nn.Identity()
        self.witness = witness
        self.register_buffer("confirmation", levels)
        self.steepness = float(steepness)
        self.noise = float(noise)
        self.proposed = nn.Identity()
        self.rescue = nn.Identity()
        self.opposition = nn.Identity()
        self.eval()

    def decide(self, past, current, *, max_bytes=256 * 1024**2):
        """Use scalar calibration and trained weights only. No metadata."""
        self._check(past, current, max_bytes)
        require(len(self.bank.left) >= 2, "need competing motion hypotheses")
        with torch.autocast(current.device.type, enabled=False):
            scores = self.compare(past, current, max_bytes=max_bytes)
            slot = scores[:, 1:].argmax(1)
            rates = self.choose(scores)
            evidence = self.explain(past, current, slot, max_bytes=max_bytes)
            whole = _level(evidence[:, :1], self.extra[0])
            local = _level(evidence[:, 1:], self.agreement)
            if self.local_limit:
                motion = (current - past).norm(dim=2)
                baseline = motion.square().mean(1, keepdim=True).sqrt().clamp_min(1.0e-20)
                residual = self.stability(motion.median(1, keepdim=True).values / baseline)
                local = local * (1.0 - _level(residual, self.extra[1]))
            approved = self.proposed(rates * torch.maximum(whole, local))
            keep = self.reader(past, current, slot, motion=self, max_bytes=max_bytes)
            sense = self.witness.representation(
                past, current, slot, motion=self, max_bytes=max_bytes
            )
            identity = self.witness.score(sense)
            old = approved * _level(identity, self.confirmation[3])
            v = split(
                past,
                current,
                motion=self,
                steepness=self.steepness,
                noise=self.noise,
                max_bytes=max_bytes,
            )
            check = self.opposition(v.agreement(self.bank))
            top, order = check.topk(2, dim=1)
            a = _level(top[:, :1], self.confirmation[0])
            b = _level(top[:, :1] - top[:, 1:], self.confirmation[1])
            c = _level(v.locality, self.confirmation[2])
            strength = (
                a * b * c * _level(identity, self.witness.band) * (order[:, :1] == slot[:, None])
            )
            fresh = self.rescue(torch.zeros_like(rates).scatter(1, slot[:, None], strength))
            grant = torch.maximum(old, fresh) if self.limit is None else self.limit(old, fresh)
            if self.background is not None:
                # The revision was trained on localized foreground change.
                # Leave the existing jitter-tolerant circuit in charge when
                # change is diffuse. Preserve the original values at both ends.
                amount = self.scope(_level(1.0 - v.locality, self.background))
                blend = torch.lerp(grant, approved, amount)
                grant = torch.where(
                    amount >= 1.0, approved, torch.where(amount <= 0.0, grant, blend)
                )
            return self.identified(self.accepted(grant) * keep)
