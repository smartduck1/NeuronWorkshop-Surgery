"""Count raw channel activity and numerical faults across an entire generation.

No per-step host synchronization. Each watched site keeps only a bounded
chunk of reductions, even for a long sequence. Every call is separate,
including recurrent visits. Does not modify tensors, scores or weights.
"""

from __future__ import annotations
from contextlib import ExitStack, contextmanager
from collections.abc import Mapping
import math
import torch
from torch import nn
from .graft import _require


class Counter:
    def __init__(self, *, threshold=0.0, chunk=512):
        _require(
            type(threshold) in (float, int)
            and math.isfinite(threshold)
            and threshold >= 0
            and type(chunk) is int
            and chunk > 0,
            "bad activation threshold or chunk",
        )
        self.threshold = float(threshold)
        self.chunk = chunk
        self.pending = []
        self.layout = None
        self.n = 0
        self.steps = 0
        self.done = False
        self._totals = None

    @torch.no_grad()
    def add(self, x):
        """Last axis is the channel. All other dimensions index observations."""
        _require(
            not self.done
            and isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.numel()
            and x.is_floating_point()
            and not x.is_meta
            and x.layout == torch.strided,
            "invalid activation",
        )
        sig = (x.size(-1), x.device, x.dtype)
        if self.layout is None:
            self.layout = sig
        _require(self.layout == sig, "activation signature changed")
        peak = x.detach().abs().amax(-1).flatten()
        valid = torch.isfinite(peak)
        active = (peak > self.threshold) & valid
        # Counts are exact integers. Preserve a double-valued maximum.
        item = (active.sum(), (~valid).sum(), torch.where(valid, peak, 0.0).amax().double())
        self.pending.append(item)
        self.n += peak.numel()
        self.steps += 1
        if len(self.pending) >= self.chunk:
            self._flush()

    def _flush(self):
        if not self.pending:
            return
        a, b, c = map(torch.stack, zip(*self.pending))
        v = (a.sum(), b.sum(), c.amax())
        if self._totals is not None:
            x, y, z = self._totals
            v = (x + v[0], y + v[1], torch.maximum(z, v[2]))
        self._totals = v
        self.pending.clear()

    def finish(self):
        _require(self.n > 0 and not self.done, "missing samples or finished profile")
        self._flush()
        self.done = True
        a, b, c = self._totals
        return dict(
            tokens=self.n,
            steps=self.steps,
            nonzero=int(a),
            nonfinite=int(b),
            peak=float(c),
            threshold=self.threshold,
        )


@contextmanager
def monitor(watches, *, threshold=0.0, chunk=512):
    """Map site names to (module, selector). Selector receives module, args, output.

    Return the signed tensor to observe. For input-side measurement,
    choose args[0] and ensure the module has no destructive in-place edits.
    The report is populated on normal context exit. Every site must run.
    """
    _require(
        isinstance(watches, Mapping)
        and watches
        and all(
            type(k) is str
            and k
            and type(v) is tuple
            and len(v) == 2
            and isinstance(v[0], nn.Module)
            and callable(v[1])
            for k, v in watches.items()
        ),
        "need named observation sites",
    )
    stats = {}
    with ExitStack() as stack:
        counters = {k: Counter(threshold=threshold, chunk=chunk) for k in watches}

        def listen(name, selector):
            def hook(m, args, output):
                with torch.no_grad():
                    counters[name].add(selector(m, args, output))

            return hook

        for k, (mod, selector) in watches.items():
            stack.enter_context(mod.register_forward_hook(listen(k, selector)))
        yield stats
    results = {k: a.finish() for k, a in counters.items()}
    stats.update(results)
