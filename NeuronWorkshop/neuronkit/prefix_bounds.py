"""Find the exact stream, token and rival restricting a linear output edit.

The model need not have a unique good answer. Use these conservative bounds
for trajectories you want to keep verbatim. For other cases use independent
grading after free generation. Neither operation grades speculative text.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .branches import Rollout
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Limits:
    upper: torch.Tensor
    stream: torch.Tensor
    step: torch.Tensor
    token: torch.Tensor
    rival: torch.Tensor
    before: torch.Tensor
    proposed: torch.Tensor
    positions: int
    keep: float

    def rows(self):
        """Return one limiting competition per proposal. Steps are zero based."""
        out = []
        for a, i, j, y, k, g, h in zip(
            *(
                v.tolist()
                for v in (
                    self.upper,
                    self.stream,
                    self.step,
                    self.token,
                    self.rival,
                    self.before,
                    self.proposed,
                )
            ),
            strict=True,
        ):
            out.append(
                dict(
                    upper=a,
                    blocker=None
                    if i < 0
                    else dict(
                        stream=i, step=j, winner=y, competitor=k, gap_before=g, gap_proposed=h
                    ),
                )
            )
        return out


def _select(tape, protect):
    _require(isinstance(tape, Rollout), "need a recorded greedy trajectory")
    tape._check()
    v = tape.data["valid"]
    _require(
        isinstance(protect, torch.Tensor)
        and protect.dtype == torch.bool
        and protect.device == v.device
        and protect.shape == (v.size(1),)
        and protect.any(),
        "protect a nonempty Boolean subset of streams",
    )
    return v & protect[None]


@torch.no_grad()
def limits(tape, weights, protect, *, keep=0.10, max_bytes=512 * 1024**2):
    """Solve every inequality through the first stop on each protected stream.

    Keep at least a fraction of each original winning margin. Ignore padding.
    The strongest frozen rival suffices because all other frozen rivals keep
    their relative order and the required fraction is between zero and one.
    For ties, keeping a nonnegative gap suffices under identical tie breaking.
    Exact in affine score space only. Re-check rounding and replay the model.
    """
    mask = _select(tape, protect)
    _require(
        type(keep) in (int, float)
        and 0 < keep < 1
        and type(max_bytes) is int
        and max_bytes > 0
        and isinstance(weights, torch.Tensor)
        and weights.ndim == 3
        and len(weights) > 0,
        "invalid prefix proposal",
    )
    t = tape.data
    rows = t["rows"]
    b = mask.size(1)
    c = len(rows) + 1
    need = 8 * (
        mask.numel() * c * (12 * len(weights) + 8) + len(weights) * len(rows) + 48 * len(weights)
    )
    _require(need < max_bytes, "reduce the proposal batch to fit prefix workspace")
    point = tape._logits(weights, max_bytes - need)
    same = (weights == t["weight"]).all(-1)
    point = torch.where(same[:, None, None, :], t["observed"][None], point)
    original = torch.cat((t["observed"], t["fixed"].unsqueeze(-1)), dim=-1).double()
    proposal = torch.cat(
        (point, t["fixed"][None, :, :, None].expand(len(weights), -1, -1, 1)), dim=-1
    ).double()
    # Map the actual token to its editable column or the frozen winner.
    slot = torch.searchsorted(rows, t["actual"].contiguous())
    is_row = rows[slot.clamp_max(len(rows) - 1)] == t["actual"]
    slot = slot.masked_fill(~is_row, len(rows))
    _require(((is_row | (t["actual"] == t["index"])) | ~mask).all(), "unmatched baseline winner")
    before = original.gather(-1, slot.unsqueeze(-1)) - original
    after = proposal.gather(-1, slot[None, :, :, None].expand(len(weights), -1, -1, 1)) - proposal
    _require(
        finite(before) and finite(after) and not ((before < 0) & mask[..., None]).any(),
        "invalid winning margin",
    )
    # If g is the old gap and h the proposed gap, require
    # (1-t)g + t h >= keep*g. Work in scaled units to prevent overflow.
    blocked = (after < keep * before) & mask[..., None]
    scale = after.abs().maximum(before.abs())
    scale.masked_fill_(scale == 0, 1.0)
    old = before / scale
    denominator = (old - after / scale).masked_fill(~blocked, 1.0)
    _require(not (denominator <= 0).any(), "unresolved margin precision")
    caps = ((1.0 - keep) * old / denominator).masked_fill_(~blocked, 2.0)
    upper, i = caps.flatten(1).min(1)
    has = upper <= 1.0
    r = torch.arange(len(weights), device=i.device)
    u, j = i // c, i % c
    step, stream = u // b, u % b
    competitor = torch.where(
        j == len(rows), t["index"][step, stream], rows[j.clamp_max(len(rows) - 1)]
    )

    def hidden(x):
        return x.masked_fill(~has, -1)

    return Limits(
        upper.clamp(0.0, 1.0),
        hidden(stream),
        hidden(step),
        hidden(t["actual"][step, stream]),
        hidden(competitor),
        before[step, stream, j].masked_fill(~has, 0.0),
        after[r, step, stream, j].masked_fill(~has, 0.0),
        int(mask.sum()),
        float(keep),
    )


@torch.no_grad()
def constrain(tape, weights, protect, *, keep=0.10, attempts=8, max_bytes=512 * 1024**2):
    """Scale proposals and re-check the actual stored rows against the tape.

    For each failing proposal halve its remaining strength, then fall back to
    the recorded base if the storage dtype still violates a required margin.
    Returns stored output rows, applied strengths and an explanation.
    A zero coefficient is a rejection. Even full retention in this forecast
    never authorizes a checkpoint promotion.
    """
    _require(type(attempts) is int and 1 <= attempts <= 64, "invalid backoff limit")
    start = limits(tape, weights, protect, keep=keep, max_bytes=max_bytes)
    base = tape.weight.unsqueeze(0)
    _require(weights.numel() * 32 < max_bytes, "blend exceeds prefix budget")
    amount = start.upper
    tries = torch.zeros_like(amount, dtype=torch.long)
    for i in range(attempts + 2):
        proposed = torch.lerp(base.double(), weights.double(), amount[:, None, None]).to(
            weights.dtype
        )
        _require(finite(proposed), "nonfinite stored blend")
        verified = limits(tape, proposed, protect, keep=keep, max_bytes=max_bytes)
        bad = verified.stream >= 0
        if not bad.any():
            # Leave no-op rows unchanged even if the fitted coefficient
            # rounded every modified scalar back to its original value.
            same = (proposed == base).flatten(1).all(-1)
            amount = amount.masked_fill(same, 0.0)
            return (
                proposed,
                amount,
                dict(
                    original=start.rows(),
                    backoffs=tries.tolist(),
                    kept=start.positions,
                    rounded_to_base=same.tolist(),
                    verified_prefix=True,
                ),
            )
        tries = tries + bad.long()
        amount = torch.where(bad, amount * 0.5 if i < attempts else 0.0, amount)
    raise RuntimeError("no-op control failed after rounding")
