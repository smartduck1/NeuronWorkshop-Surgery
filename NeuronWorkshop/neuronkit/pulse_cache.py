"""Follow the decoder's own KV cache for one or more coincidence circuits.

Enter AFTER all Coincidence.connect(..., mode="stream", stream=s)
contexts so their completion hooks run first. Discard their KV caches
at exit or on any exception. Generation calls must be sequential.
"""

from contextlib import contextmanager
import weakref

import torch
from torch import nn

from .coincidence import Stream
from .conduit import cache_before, cache_after, _length
from .object_store import require


def geometry(args, kwargs):
    x = [a for a in [*args, kwargs.get("input_ids"), kwargs.get("inputs_embeds")] if a is not None]
    require(
        len(x) == 1
        and isinstance(x[0], torch.Tensor)
        and x[0].ndim in (2, 3)
        and min(x[0].shape) > 0,
        "one sequence tensor is required",
    )
    return tuple(x[0].shape[:2])


class Registry:
    """Detached [batch,1,1] eligibility left by each connected event stream."""

    def __init__(self):
        self._items = {}

    def clear(self):
        self._items.clear()

    def _read(self, cache, n):
        if not n:
            return None
        row = self._items.get(id(cache))
        require(
            row is not None and row[0]() is cache and row[1] == n,
            "unknown, stale or jumped pulse history",
        )
        return row[2]

    def _write(self, cache, n, state):
        require(_length(cache) == n and n > 0, "KV length and pulse history diverged")
        key = id(cache)

        def remove(ref):
            old = self._items.get(key)
            if old is not None and old[0] is ref:
                self._items.pop(key, None)

        self._items[key] = weakref.ref(cache, remove), n, state

    def select(self, cache, order, *, copy_to=None, max_bytes=16 * 1024**2):
        """Immediately follow a KV row reorder, duplication or branch."""
        n = _length(cache)
        h = self._read(cache, n)
        require(
            h is not None
            and isinstance(order, torch.Tensor)
            and order.dtype == torch.long
            and order.ndim == 1
            and len(order)
            and order.min() >= 0
            and order.max() < len(h[0])
            and type(max_bytes) is int
            and max_bytes >= len(order) * 4 * len(h),
            "bad beam order or budget",
        )
        self._write(
            cache if copy_to is None else copy_to,
            n,
            tuple(x.index_select(0, order.to(x.device)) for x in h),
        )


@contextmanager
def track(root, *streams, before=cache_before, after=cache_after, shape=geometry):
    """Keep one eligibility history per cache instance. No cache means fresh input."""
    require(
        isinstance(root, nn.Module)
        and not root.training
        and streams
        and all(isinstance(s, Stream) and s._prior is None for s in streams)
        and len(set(streams)) == len(streams)
        and all(callable(x) for x in (before, after, shape)),
        "expected fresh independent event streams",
    )
    table = Registry()
    call = None

    def prepare(m, args, kwargs):
        nonlocal call
        require(call is None, "nested pulse trial")
        cache = before(args, kwargs)
        n = _length(cache) if cache is not None else 0
        rows, steps = shape(args, kwargs)
        require(
            type(rows) is type(steps) is int and min(rows, steps) > 0, "invalid sequence geometry"
        )
        prev = table._read(cache, n)
        require(prev is None or len(prev[0]) == rows, "reorder every cache explicitly")
        for i, stream in enumerate(streams):
            stream._prior = None if prev is None else prev[i]
        call = cache, n + steps, rows, prev

    def commit(m, args, out):
        nonlocal call
        h = call
        call = None
        now = tuple(s._prior for s in streams)
        for s in streams:
            s.reset()
        if out is None:
            return
        require(h is not None, "missing pulse initialization")
        cache, length, rows, prev = h
        require(
            all(
                isinstance(q, torch.Tensor)
                and q.shape == (rows, 1, 1)
                and q.dtype == torch.float32
                and not q.requires_grad
                and (prev is None or q is not prev[i])
                for i, q in enumerate(now)
            ),
            "enter track after all stream hooks",
        )
        updated = after(out)
        require(
            cache is None or updated is None or updated is cache,
            "cache identity changed within call",
        )
        if updated is None:
            updated = cache
        if updated is not None:
            table._write(updated, length, now)

    try:
        with (
            root.register_forward_pre_hook(prepare, with_kwargs=True),
            root.register_forward_hook(commit, always_call=True),
        ):
            yield table
    finally:
        call = None
        table.clear()
        for s in streams:
            s.reset()
