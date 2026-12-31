"""Explicit, bounded, causal state for streaming tensor programs.

One Trace per model step. Every operation records exactly its own
continuation, with no reference to the previous prompt. Fork a prefix
by passing the same immutable state twice. Reorder beams explicitly.
This cache is for isolated inference. Never reuse after model edits.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
from .object_store import require
from .systems import finite


@dataclass(frozen=True)
class State:
    binding: str
    length: int
    signature: tuple
    items: tuple

    @property
    def size(self):
        return sum(v.numel() * v.element_size() for v in self.items)

    def validate(self, *, binding=None, batch=None):
        require(
            type(self.length) is int
            and self.length > 0
            and type(self.binding) is str
            and self.binding
            and (binding is None or binding == self.binding)
            and type(self.signature) is tuple
            and type(self.items) is tuple
            and len(self.items) == len(self.signature) > 0,
            "wrong cached state",
        )
        reference = None
        for spec, x in zip(self.signature, self.items, strict=True):
            require(
                type(spec) is tuple
                and len(spec) == 3
                and spec[0] in ("sum", "lag", "max", "product")
                and type(spec[1]) is int
                and type(spec[2]) is tuple
                and isinstance(x, torch.Tensor)
                and x.ndim >= 2
                and x.shape[1:] == (spec[1], *spec[2])
                and x.is_floating_point()
                and not x.requires_grad
                and finite(x)
                and (batch is None or len(x) == batch),
                "invalid stored stream item",
            )
            key = len(x), x.device
            if reference is None:
                reference = key
            require(key == reference, "mixed cache rows")
        return self

    def select(self, order, *, max_bytes=64 * 1024**2):
        self.validate()
        n = len(self.items[0])
        require(
            isinstance(order, torch.Tensor)
            and order.dtype == torch.long
            and order.ndim == 1
            and len(order) > 0
            and order.min() >= 0
            and order.max() < n
            and type(max_bytes) is int
            and max_bytes >= self.size // n * len(order),
            "bad cache reordering or budget",
        )
        ix = order.to(self.items[0].device)
        return State(
            self.binding,
            self.length,
            self.signature,
            tuple(t.index_select(0, ix) for t in self.items),
        )


class Trace:
    """Chunked cumulative reductions and unit delays with one open step.

    Give a binding specific to the model, weights, computation and stream
    identity. Calls must keep their order and feature geometry. Validation
    at trust boundaries is the caller's responsibility. Floating point
    reductions may depend on chunk sizes, unlike small exact integer sums.
    """

    def __init__(self, binding, previous=None, *, max_bytes=64 * 1024**2):
        require(
            type(binding) is str
            and binding
            and type(max_bytes) is int
            and max_bytes >= 1
            and (
                previous is None
                or (
                    isinstance(previous, State)
                    and previous.binding == binding
                    and type(previous.length) is int
                    and previous.length > 0
                    and len(previous.items) == len(previous.signature) > 0
                )
            ),
            "invalid stream or binding",
        )
        self.binding = binding
        self.previous = previous
        self.signature = []
        self.items = []
        self.bytes = 0
        self.max_bytes = max_bytes
        self.key = None
        self.closed = False

    def _prepare(self, x, kind, n):
        require(
            isinstance(x, torch.Tensor)
            and x.is_floating_point()
            and x.layout == torch.strided
            and not x.is_meta
            and x.ndim >= 2
            and x.numel()
            and type(n) is int
            and n > 0
            and not self.closed,
            "bad stream tensor, shift or lifecycle",
        )
        now = len(x), x.size(1), x.device
        if self.key is None:
            self.key = now
        require(self.key == now, "unaligned stream operation")
        spec = kind, n, tuple(x.shape[2:])
        self.bytes += n * (x.numel() // x.size(1)) * x.element_size()
        require(self.bytes <= self.max_bytes, "stream cache exceeds budget")
        self.signature.append(spec)
        if self.previous is None:
            return None
        i = len(self.items)
        prior = self.previous
        require(
            i < len(prior.items) and prior.signature[i] == spec, "stream operation schedule changed"
        )
        v = prior.items[i]
        require(
            isinstance(v, torch.Tensor)
            and v.dtype == x.dtype
            and v.device == x.device
            and v.shape == (len(x), n, *x.shape[2:])
            and not v.requires_grad,
            "misaligned stream state",
        )
        return v

    def _store(self, v):
        self.items.append(v.detach().clone(memory_format=torch.contiguous_format))

    def sum(self, x):
        prior = self._prepare(x, "sum", 1)
        y = x.cumsum(1)
        if prior is not None:
            y = y + prior
        self._store(y[:, -1:])
        return y

    def product(self, x):
        prior = self._prepare(x, "product", 1)
        y = x.cumprod(1)
        if prior is not None:
            y = y * prior
        self._store(y[:, -1:])
        return y

    def maximum(self, x):
        prior = self._prepare(x, "max", 1)
        y = x.cummax(1).values
        if prior is not None:
            y = torch.maximum(y, prior)
        self._store(y[:, -1:])
        return y

    def _extend(self, x, length):
        prior = self._prepare(x, "lag", length)
        if prior is None:
            prior = x.new_zeros(len(x), length, *x.shape[2:])
        v = torch.cat([prior, x], 1)
        self._store(v[:, -length:])
        return v

    def previous_value(self, x):
        """One position of delay. First sample is zero."""
        return self._extend(x, 1)[:, :-1]

    def history(self, x, length):
        """Preceding values of a scalar feature, newest first."""
        require(
            isinstance(x, torch.Tensor) and x.ndim == 3 and x.size(-1) == 1,
            "expected a scalar stream",
        )
        v = self._extend(x, length).squeeze(-1)
        return v.unfold(1, length, 1)[:, :-1].flip(-1)

    def finish(self):
        require(
            not self.closed
            and self.key is not None
            and len(self.items) == len(self.signature)
            and (self.previous is None or len(self.items) == len(self.previous.items)),
            "empty, closed or incomplete stream",
        )
        self.closed = True
        n = 0 if self.previous is None else self.previous.length
        return State(self.binding, n + self.key[1], tuple(self.signature), tuple(self.items))
