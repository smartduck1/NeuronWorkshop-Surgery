"""Cached interchanges of internal activations during generation.

A donor may end its answer before the recipient. Repeated live swaps can
then transfer padding or silence, which can make a successful transplant
look defective. Save a pre-response feature before donor retirement.
Exchange it only at that time and on later calls. Preserve every earlier
position. Run a self-copy, a live exchange, a cut and a free control too.

Scope one latch to one prefill plus its incremental decoding calls.
The caller is responsible for locating a stable hidden variable and the
last common causal column of a left-padded prefill. This is a diagnostic,
never a deployment route. A frozen feature may lose real time variation.
"""

from __future__ import annotations
from contextlib import contextmanager

import torch
from torch import nn

from .object_store import require
from .systems import finite


class Interchange:
    """A fixed row permutation, kept across the life of one decode batch."""

    def __init__(self, order, *, max_bytes=64 * 1024**2):
        require(
            isinstance(order, torch.Tensor)
            and order.ndim == 1
            and len(order)
            and order.dtype == torch.long
            and type(max_bytes) is int
            and max_bytes > 0
            and order.numel() * 8 <= max_bytes,
            "need a bounded row permutation",
        )
        p = order.detach().cpu().clone()
        require(torch.equal(p.sort().values, torch.arange(len(p))), "non-bijective row order")
        self._order = p
        self.max_bytes = max_bytes
        self.calls = 0
        self.length = 0
        self.width = None
        self._stored = None
        self._closed = False
        self._changed = None

    def __call__(self, tensor):
        """Take [batch,time,features...] and return an edited tensor of the same type."""
        require(
            not self._closed
            and isinstance(tensor, torch.Tensor)
            and tensor.ndim >= 3
            and len(tensor) == len(self._order)
            and min(tensor.shape) > 0
            and tensor.is_floating_point()
            and not (tensor.requires_grad and torch.is_grad_enabled()),
            "invalid call to inference interchange",
        )
        x = tensor
        first = self.calls == 0
        nbytes = (
            x.element_size() * (x.numel() + 3 * x[:, 0].numel())
            + x.numel()
            + x.size(0) * x.size(1)
            + self._order.numel() * 32
        )
        require(nbytes <= self.max_bytes, "intervention exceeds byte budget")
        if first:
            selected = x.detach()[:, -1:]
            require(finite(selected), "nonfinite donor")
            preserved = selected.contiguous().clone()
            prior = preserved.index_select(0, self._order.to(x.device))
            self.width = x.size(1)
        else:
            preserved, prior = self._stored
            require(
                preserved.shape == x[:, :1].shape
                and preserved.dtype == x.dtype
                and preserved.device == x.device,
                "row, dtype, device or feature change during intervention",
            )
        # Record drift relative to each recipient's own prefill before
        # exchanging. Defer transfer of this small statistic until summary.
        mask = x[:, -1:] if first else x
        moved = (mask != preserved).flatten(start_dim=2).any(-1).sum(-1)
        value = x.clone()
        if first:
            value[:, -1:] = prior
        else:
            value[:] = prior
        self._stored = preserved, prior
        self._changed = moved if first else self._changed + moved
        self.length += mask.size(1)
        self.calls += 1
        return value

    def report(self):
        require(self.calls and not self._closed, "empty or closed intervention")
        changed = self._changed.tolist()
        return dict(
            batch=len(self._order),
            prefill=self.width,
            calls=self.calls,
            compared=self.length,
            drift=changed,
            donor_drift=[changed[k] for k in self._order.tolist()],
        )

    def clear(self):
        self._stored = None
        self._closed = True
        self._changed = None


@contextmanager
def sustain(module, order, *, field=None, max_bytes=64 * 1024**2):
    """Edit output, or one field of a plain tuple. Report inside context.

    Use an isolated inference model without beam reordering, speculation,
    retries or reprefills. Compare drift on the self-copy and verify the
    first call actually ends at the intended causal point.
    """
    require(
        isinstance(module, nn.Module)
        and not module.training
        and (field is None or type(field) is int and field >= 0),
        "bad inference target or field",
    )
    unit = Interchange(order, max_bytes=max_bytes)

    def hook(m, args, result):
        if field is None:
            return unit(result)
        require(type(result) is tuple and field < len(result), "missing target field")
        return (*result[:field], unit(result[field]), *result[field + 1 :])

    try:
        with module.register_forward_hook(hook):
            yield unit
            require(unit.calls > 0, "dormant intervention")
    finally:
        unit.clear()
