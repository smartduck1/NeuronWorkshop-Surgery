"""Bounded activation recorder. Keep the most extreme states without a per-token CPU sync."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Peaks:
    tokens: int
    positive: torch.Tensor
    hot: torch.Tensor
    locations: torch.Tensor
    score: torch.Tensor
    state: torch.Tensor

    def lookup(self, channels=None):
        """Top observations per channel merged into one chronologically ordered matrix."""
        a = self.locations
        if channels is not None:
            _require(
                isinstance(channels, (tuple, list))
                and channels
                and all(type(i) is int and 0 <= i < len(a) for i in channels),
                "invalid channel",
            )
            a = a[list(channels)]
        ids = a.reshape(-1).unique(sorted=True)
        return ids, self.state[
            torch.searchsorted(self.locations.reshape(-1).unique(sorted=True), ids)
        ]


class Tracker:
    """Track raw signed gate scores, with exact counts and stable ties.

    Feed states [..., features] and scores [..., gates] in matching order.
    Positive means strictly positive. hot counts rows with any positive gate.
    Locations are zero-based in concatenated row-major order. Snapshots
    contain activations and may be private. Use the row IDs for local replay.
    """

    def __init__(self, keep=16, *, chunk=4096, max_bytes=256 * 1024**2):
        _require(
            all(type(t) is int and t > 0 for t in (keep, chunk, max_bytes)), "bad recorder budget"
        )
        self.keep, self.chunk, self.max_bytes = keep, chunk, max_bytes
        self.signature = None
        self.total = 0
        self.filled = 0
        self.top = 0
        self.closed = False

    def _open(self, x, y):
        n, c, d, k = self.chunk, y.size(-1), x.size(-1), self.keep
        # Peak forecast includes one new and one old retained set, sorting
        # arrays and scratch for validation. Excludes backend sort workspace.
        r = x.element_size() * d
        estimate = (
            (3 * n + 5 * k * c) * r + (n + k) * c * (y.element_size() * 5 + 72) + d * k * c + 64 * c
        )
        _require(estimate <= self.max_bytes, "recorder exceeds budget")
        self.estimated = estimate
        device = x.device
        self.states = x.new_empty(n, d)
        self.scores = y.new_empty(n, c)
        self.values = y.new_empty(c, 0)
        self.rows = torch.empty((c, 0), device=device, dtype=torch.long)
        self.memory = x.new_empty((c, 0, d))
        self.positive = torch.zeros(c, device=device, dtype=torch.long)
        self.hot = self.positive.new_zeros(())
        self.invalid = self.hot.new_zeros(())
        self.signature = (device, x.dtype, d, y.dtype, c)

    def _flush(self):
        n = self.filled
        if not n:
            return
        x, y = self.states[:n], self.scores[:n]
        for a in (x, y):
            lo, hi = torch.aminmax(a)
            self.invalid.add_((~torch.isfinite(torch.stack((lo, hi)))).sum())
        pos = y > 0
        self.positive += pos.sum(0)
        self.hot += pos.any(1).sum()
        v = torch.cat([self.values, y.T], 1)
        # Older rows come first. Preserve ties even when several chunks meet.
        keep = min(v.size(1), self.keep)
        ix = v.argsort(dim=1, descending=True, stable=True)[:, :keep].contiguous()
        self.values = v.gather(1, ix)
        prev = self.top
        self.top = keep
        bank = x[(ix - prev).clamp_min(0)]
        ids = (ix - prev) + (self.total - n)
        if prev:
            old = ix < prev
            src = ix.clamp_max(prev - 1)
            self.rows = torch.where(old, self.rows.gather(1, src), ids)
            self.memory = torch.where(
                old[:, :, None], self.memory.gather(1, src[..., None].expand_as(bank)), bank
            )
        else:
            self.rows = ids
            self.memory = bank
        self.filled = 0

    @torch.no_grad()
    def push(self, states, scores):
        """Copies incoming rows. Does not retain the computation graph or require contiguous input."""
        _require(
            not self.closed
            and all(
                isinstance(t, torch.Tensor)
                and t.ndim >= 2
                and t.layout == torch.strided
                and t.is_floating_point()
                and t.numel()
                and not t.is_meta
                for t in (states, scores)
            )
            and states.device == scores.device
            and states.shape[:-1] == scores.shape[:-1],
            "invalid sample",
        )
        if self.signature is None:
            self._open(states, scores)
        _require(
            self.signature
            == (states.device, states.dtype, states.size(-1), scores.dtype, scores.size(-1)),
            "feature signature changed",
        )

        def consume(x, y):
            # Recurse on leading dimensions to avoid a giant layout copy.
            if x.ndim > 2 and (not x.is_contiguous() or not y.is_contiguous()):
                for a, b in zip(x, y):
                    consume(a, b)
                return
            x = x.reshape(-1, x.size(-1))
            y = y.reshape(-1, y.size(-1))
            j = 0
            while j < len(x):
                take = min(len(x) - j, self.chunk - self.filled)
                end = self.filled + take
                self.states[self.filled : end].copy_(x[j : j + take])
                self.scores[self.filled : end].copy_(y[j : j + take])
                self.filled = end
                self.total += take
                j += take
                if end == self.chunk:
                    self._flush()

        consume(states, scores)

    @torch.no_grad()
    def finish(self):
        _require(self.total and not self.closed, "empty or closed recorder")
        self.closed = True
        self._flush()
        _require(not self.invalid.item() and finite(self.values), "nonfinite trace, discard it")
        ids = self.rows.flatten()
        order = ids.argsort(stable=True)
        slot = ids[order]
        first = torch.cat(
            [torch.ones(1, device=ids.device, dtype=torch.bool), slot[1:] != slot[:-1]]
        )
        features = self.memory.flatten(0, 1)[order[first]]
        del self.memory, self.states, self.scores
        return Peaks(self.total, self.positive, self.hot, self.rows, self.values, features)
