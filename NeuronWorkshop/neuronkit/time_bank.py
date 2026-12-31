"""Causal memory for a pair of observations and an anticipated third view.

The raw sensor stream and an internally predicted stream are separate
inputs. The latter can never become an observed past or present. At
each step the bank identifies the most recent complete adjacent pair.
Nonvisual text retains access to a completed pair but breaks adjacency.
A partial or isolated fresh observation invalidates the older pair.
A caller can inspect the three images without a question, and a learned
reader can later reactivate them in the original visual projection.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .object_store import require


def _same(x, ref):
    return isinstance(x, torch.Tensor) and x.device == ref.device and x.dtype == ref.dtype


@dataclass(frozen=True)
class Frames:
    """Compact gather plan. The continuation is [batch,1,3*width+2].

    read expects a dynamic selection of (row,time) coordinates. It
    returns [selections,3,width], with zeros at invalid times. Returned
    continuation is one pair, never a growing history of text tokens.
    """

    actual: torch.Tensor
    imagined: torch.Tensor
    index: torch.Tensor
    valid: torch.Tensor
    end: torch.Tensor

    def read(self, row, step, *, max_bytes=256 * 1024**2):
        n, t = self.index.shape
        d = self.actual.shape[-1]
        require(
            isinstance(row, torch.Tensor)
            and isinstance(step, torch.Tensor)
            and row.ndim == 1
            and row.shape == step.shape
            and row.device == step.device == self.actual.device
            and row.dtype == step.dtype == torch.long
            and type(max_bytes) is int
            and max_bytes >= len(row) * (12 * d * self.actual.element_size() + 128),
            "bad selection or read budget",
        )
        require(
            bool(((row >= 0) & (row < n) & (step >= 0) & (step < t)).all()),
            "invalid memory address",
        )
        return self._take(row, step)

    def _take(self, row, step):
        ix = self.index[row, step]
        v = torch.stack(
            (self.actual[row, ix - 1], self.actual[row, ix], self.imagined[row, ix - 1]), 1
        )
        return torch.where(self.valid[row, step, None, None], v, 0.0)

    def memory_bytes(self):
        """Retained storage by payload in a fresh result without graph tape."""
        return sum(
            q.numel() * q.element_size()
            for q in (self.actual, self.imagined, self.index, self.valid, self.end)
        )


class Register(nn.Module):
    """Bind three simultaneous sensory states using causal integer addressing.

    Batch first. Inputs are [N,T,D]. The presence signal [N,T,1] must
    come from the sensor, before language feedback. Values >=1 indicate
    full observations, values strictly between 0 and 1 are partial.
    Supply finite activations and use a fresh continuation after a weight
    change. max_bytes limits dense work buffers, excluding saved gradients.
    """

    def __init__(self):
        super().__init__()
        self.last = nn.Identity()
        self.eval()

    def forward(self, raw, forecast, presence, *, prior=None, max_bytes=256 * 1024**2):
        require(
            isinstance(raw, torch.Tensor)
            and raw.ndim == 3
            and min(raw.shape) > 0
            and raw.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            and _same(forecast, raw)
            and forecast.shape == raw.shape
            and isinstance(presence, torch.Tensor)
            and presence.device == raw.device
            and presence.is_floating_point()
            and presence.shape == (*raw.shape[:2], 1),
            "invalid temporal inputs",
        )
        n, t, d = raw.shape
        width = self.width(d)
        require(
            prior is None or _same(prior, raw) and prior.shape == (n, 1, width),
            "invalid temporal continuation",
        )
        require(
            type(max_bytes) is int
            and max_bytes >= n * (raw.element_size() * d * (2 * t + 28) + 192 * (t + 2)),
            "temporal memory exceeds budget",
        )
        if prior is None:
            prior = raw.new_zeros(n, 1, width)
        old, now, anticipated, seen, pair = prior.split([d, d, d, 1, 1], dim=-1)
        # Column zero holds the raw previous frame of an existing pair.
        # Column one is an old current frame, or the empty predecessor.
        actual = torch.cat([old, now, raw], 1)
        imagined = torch.cat([anticipated, forecast], 1)
        p = presence[..., 0]
        observed = p >= 1.0
        # Treat invalid sensor confidence as a partial arrival, never a
        # valid new pair. Do not let an invalid confidence preserve memory.
        observed = observed & torch.isfinite(p)
        adjacent = torch.cat([seen[..., 0] >= 1.0, observed[:, :-1]], 1)
        complete = torch.cat([pair[..., 0] >= 1.0, observed & adjacent], 1)
        event = p != 0.0
        steps = torch.arange(2, t + 2, device=p.device)
        ix = torch.where(event, steps, 1).cummax(dim=1).values
        valid = complete.gather(1, ix - 1)
        row = torch.arange(n, device=raw.device)
        last = ix[:, -1]
        eligible = valid[:, -1:]
        head = observed[:, -1:]
        # Retain an isolated newest frame only while the very next
        # element could form a pair. Discard all expired content.
        prior_frame = torch.where(eligible, actual[row, last - 1], 0.0)
        live = torch.where(eligible | head, actual[row, last], 0.0)
        preview = torch.where(eligible, imagined[row, last - 1], 0.0)
        triple = self.last(torch.stack((prior_frame, live, preview), 1))
        end = torch.cat((triple.flatten(1), head.to(raw.dtype), eligible.to(raw.dtype)), 1)[:, None]
        return Frames(actual, imagined, ix, valid, end)

    @staticmethod
    def width(d):
        require(type(d) is int and d > 0, "positive visual width required")
        return 3 * d + 2
