"""Learn attention keys for an ordered sequence of internal events.

The event annotations and their readouts are training measurements. They
never enter the fitted inference projections. Earlier events cannot depend
on a later instruction. Give them the same rank in both long and short
sequences. A stronger later key can supersede a weaker earlier one.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .attention import _floating
from .systems import finite


@torch.no_grad()
def examples(states, stage, signals, end, levels, *, stride=1):
    """Produce 'events' and 'context' batches for Moments.

    stage [batch, time] is zero at non-events, 1 for a first event, 2 for
    a second and so on. signals [batch, time, channels] contain the measured
    upstream value at each event, zero elsewhere. end is an inclusive cutoff.
    targets have levels + channels + 1 columns. stride>1 subsamples background
    in a fixed phase across rows. Events are never dropped.
    """
    _require(
        _floating(states, 3)
        and _floating(signals, 3)
        and states.shape[:2] == signals.shape[:2]
        and type(levels) is int
        and 1 <= levels <= states.size(1)
        and type(stride) is int
        and stride > 0
        and isinstance(stage, torch.Tensor)
        and isinstance(end, torch.Tensor)
        and stage.shape == states.shape[:2]
        and end.shape == (len(states),)
        and stage.dtype == end.dtype == torch.long
        and states.device == signals.device == stage.device == end.device,
        "invalid event data",
    )
    n, t = stage.shape
    col = torch.arange(t, device=stage.device)[None, :]
    valid = col <= end[:, None]
    mask = stage > 0
    _require(
        end.min() >= 0
        and end.max() < t
        and mask.any(1).all()
        and not (mask & ~valid).any()
        and stage.min() >= 0
        and stage.max() <= levels
        and (mask.cumsum(1)[mask] == stage[mask]).all()
        and not signals[~mask].any(),
        "event order, padding, or inactive values are invalid",
    )
    selected = (col + torch.arange(n, device=stage.device)[:, None]) % stride == 0
    for name, keep in (("events", mask), ("context", valid & ~mask & selected)):
        if not keep.any():
            continue
        y = torch.nn.functional.one_hot(stage[keep], levels + 1)[:, 1:].to(signals)
        s = signals[keep]
        yield name, (states[keep], torch.cat((y, s, s.new_ones(len(s), 1)), dim=1))


@dataclass(frozen=True)
class Reader:
    keys: torch.Tensor
    values: torch.Tensor
    anchor: torch.Tensor

    def projections(self):
        """Interleaved by type, keys then values then anchor, for a single GEMM."""
        return torch.cat((self.keys, self.values, self.anchor[:, None]), dim=1)

    @torch.no_grad()
    def predict(self, states, last, strength, *, max_bytes=512 * 1024**2):
        """Predict a positive query using slow-rotation coordinates.

        A planning estimate with zero rotation and no output gate or final
        normalization. Recheck actual attention and the rest of the model.
        Returns a response vector and per-position attention weights.
        """
        _require(
            _floating(states, 3)
            and states.size(2) == len(self.keys)
            and self.keys.device == states.device
            and type(strength) in (int, float)
            and math.isfinite(strength)
            and strength > 0
            and isinstance(last, torch.Tensor)
            and last.dtype == torch.long
            and last.shape == (len(states),)
            and last.min() >= 0
            and last.max() < states.size(1),
            "bad attention inputs",
        )
        n, t, d = states.shape
        r = self.values.size(1)
        temp = 4 * t * (d + 12 * r + 8)
        fixed = 4 * r * n * (1 + t) + 8 * d * (2 * r + 1)
        _require(type(max_bytes) is int and max_bytes >= fixed + temp, "prediction exceeds budget")
        P = self.projections().float()
        batch = max(1, (max_bytes - fixed) // temp)
        out = P.new_empty(n, r)
        alpha = P.new_empty(n, t, r)
        col = torch.arange(t, device=P.device)
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            z = states[sl].float() @ P
            raw = torch.cat((z[:, :, :r], z[:, :, -1:]), 2)
            scaled = torch.nn.functional.normalize(raw, dim=2)[:, :, :r] * strength
            future = col[None, :] > last[sl, None].to(P.device)
            alpha[sl] = scaled.masked_fill(future[:, :, None], -torch.inf).softmax(1)
            out[sl] = (alpha[sl] * z[:, :, r : r * 2]).sum(1)
            del z, raw, scaled
        _require(finite(out) and finite(alpha), "prediction overflow")
        return out, alpha

    def build(self, trigger, out, **geometry):
        """Compile a candidate for a compatible dynamic GQA attention block."""
        from .gqa import compile_group

        return compile_group(self.keys, self.values, self.anchor, trigger, out, **geometry)


@torch.no_grad()
def reader(weight, levels, *, storage=torch.float16):
    """Compress measured stage directions into a shared increasing priority key.
    Supply a strictly increasing list of positive key amplitudes."""
    _require(
        _floating(weight, 2)
        and isinstance(levels, (list, tuple))
        and 0 < len(levels) < weight.size(1) - 1
        and storage in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in levels)
        and all(a < b for a, b in zip(levels, levels[1:])),
        "invalid priorities or projections",
    )
    level = weight.new_tensor(levels, dtype=torch.float64)
    key = (weight[:, : len(levels)].double() @ level).to(storage)
    value = weight[:, len(levels) : -1].to(storage, copy=True)
    anchor = weight[:, -1].to(storage, copy=True)
    _require(finite(key) and finite(value) and finite(anchor), "reader overflow")
    return Reader(key[:, None].expand_as(value).contiguous(), value, anchor)
