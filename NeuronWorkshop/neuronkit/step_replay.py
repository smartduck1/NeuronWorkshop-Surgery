"""Checked conditional suffix replay inside a decoder step.

Capture adjacent eval blocks during generation. Replay the chosen step with
fresh position tensors and a private copy of each layer's *prior* cache.
Weights of the suffix may vary after matching its unmodified hidden state.
A change to earlier token history requires a new full run. This tool only
answers questions conditional on the captured prefix and previous cache.
"""

from __future__ import annotations
from contextlib import ExitStack, contextmanager
import copy
import math
from types import MappingProxyType
import torch
from .graft import _require
from .systems import finite


class _Slot:
    def __init__(self, layer, index):
        self.layer, self.index = layer, index
        self.used = False

    def update(self, key, value, index, *args, **kwargs):
        _require(index == self.index and not self.used, "unexpected KV update")
        self.used = True
        return self.layer.update(key, value, *args, **kwargs)


class _Cache:
    """One initialized layer. Its update must be independent of other layers."""

    def __init__(self, original, index, clone):
        _require(
            hasattr(original, "layers")
            and type(index) is int
            and 0 <= index < len(original.layers)
            and not getattr(original, "offloading", False),
            "expected an initialized local layer cache",
        )
        obj = original.layers[index]
        _require(
            hasattr(obj, "update")
            and hasattr(obj, "__dict__")
            and getattr(obj, "is_initialized", True),
            "unsupported cache layer",
        )
        self.shell = copy.copy(obj)
        _require(self.shell is not obj and self.shell.__dict__ is not obj.__dict__, "aliased cache")
        self.shell.__dict__.clear()
        self.attrs = clone(vars(obj))
        self.index = index

    def checkout(self):
        obj = copy.copy(self.shell)
        _require(obj is not self.shell and obj.__dict__ is not self.shell.__dict__, "shared cache")
        obj.__dict__.update(_fresh(self.attrs))
        return _Slot(obj, self.index)


def _tree(x, convert):
    if isinstance(x, torch.Tensor):
        return convert(x)
    if isinstance(x, _Cache):
        return x.checkout()
    if type(x) is dict:
        _require(all(type(k) in (str, int) for k in x), "unknown replay key")
        return {k: _tree(v, convert) for k, v in x.items()}
    if type(x) is tuple:
        return tuple(_tree(v, convert) for v in x)
    if type(x) is list:
        return [_tree(v, convert) for v in x]
    _require(
        x is None
        or type(x) in (int, bool, str)
        or type(x) is float
        and math.isfinite(x)
        or isinstance(x, (torch.device, torch.dtype)),
        "unsupported cache attribute or block argument",
    )
    return x


def _fresh(v):
    return _tree(v, lambda t: t.detach().clone())


def _same(a, b):
    return a.dtype == b.dtype and a.device == b.device and a.shape == b.shape and torch.equal(a, b)


def _signature(chain):
    items = []
    for block in chain:
        for m in block.modules():
            _require(not m.training, "eval mode required throughout")
            items.append(id(m))
        for t in list(block.parameters()) + list(block.buffers()):
            _require(not t.is_inference(), "capture model outside inference_mode to track versions")
            items.append((id(t), t._version, t.data_ptr(), t.shape, t.stride(), t.dtype, t.device))
    return tuple(items)


class Step:
    """Only enter through capture(). Call verify() before evaluating hypotheses.

    Version checks catch ordinary in-place tensor updates. A model using
    untracked data writes, stochastic code, checkpointing or mutable global
    inputs must be verified independently. No model state is edited here.
    """

    def __init__(self, chain, prior, cache_keys, budget):
        self._chain = chain
        self._prior = prior
        self._budget = budget
        self._inputs = []
        self._initial = None
        self._expect = None
        self._versions = []
        self._keys = cache_keys
        self._checked = False
        self._active = True
        self._busy = False
        self.bytes = 0
        self.verified = False
        self._before = _signature(chain)
        self._upstream = _signature(prior)

    @torch.inference_mode(False)
    @torch.no_grad()
    def _clone(self, x):
        def tensor(t):
            _require(not t.is_meta and t.layout == torch.strided, "unsupported replay tensor")
            self.bytes += t.numel() * t.element_size()
            _require(self.bytes <= self._budget, "capture exceeds budget")
            a = t.detach().clone()
            self._versions.append((a, a._version))
            return a

        return _tree(x, tensor)

    def _start(self, i, args, kw):
        _require(
            i == len(self._inputs)
            and args
            and isinstance(args[0], torch.Tensor)
            and args[0].is_floating_point()
            and finite(args[0]),
            "wrong step, block order, or hidden state",
        )
        if i:
            _require(
                self._expect is not None and _same(args[0], self._expect), "non-adjacent blocks"
            )
            self._expect = None
        else:
            self._initial = self._clone(args[0])
        saved = {}
        for name, x in kw.items():
            if x is not None and name in self._keys:
                saved[name] = _Cache(x, self._keys[name][i], self._clone)
            else:
                saved[name] = self._clone(x)
        self._inputs.append((self._clone(args[1:]), saved))

    def _finish(self, i, value):
        _require(
            i + 1 == len(self._inputs)
            and isinstance(value, torch.Tensor)
            and value.is_floating_point()
            and finite(value),
            "expected a single finite hidden tensor",
        )
        if i == len(self._chain) - 1:
            self._expect = self._clone(value)
        else:
            self._expect = value.detach().clone()

    def _seal(self):
        _require(
            len(self._inputs) == len(self._chain) and self._expect is not None,
            "requested step not reached",
        )
        _require(
            self._before == _signature(self._chain) and self._upstream == _signature(self._prior),
            "model changed in capture",
        )
        self._active = False

    def _restore_inputs(self):
        _require(
            not self._busy
            and not self._active
            and self._upstream == _signature(self._prior)
            and all(t._version == v for t, v in self._versions),
            "stale replay, nested replay, or upstream change",
        )
        _require(
            all(not m.training for b in self._chain for m in b.modules()), "eval mode required"
        )

    @torch.no_grad()
    def _evaluate(self):
        self._restore_inputs()
        self._busy = True
        try:
            x = self._initial.clone()
            for block, state in zip(self._chain, self._inputs, strict=True):
                args, kw = _fresh(state)
                x = block(x, *args, **kw)
                _require(
                    all(not isinstance(v, _Slot) or v.used for v in kw.values()),
                    "expected a KV update",
                )
                _require(
                    isinstance(x, torch.Tensor) and x.is_floating_point() and finite(x),
                    "invalid replay output",
                )
            _require(
                x.dtype == self._expect.dtype
                and x.shape == self._expect.shape
                and x.device == self._expect.device,
                "changed replay interface",
            )
            return x
        finally:
            self._busy = False

    def verify(self):
        self._checked = False
        self.verified = False
        _require(self._before == _signature(self._chain), "verify before changing weights")
        trial = self._evaluate()
        _require(_same(trial, self._expect), "suffix does not reproduce, capture again")
        self._checked = True
        self.verified = True
        return trial

    def replay(self):
        """Run only the suffix, conditioning on the captured state. Use an isolated model."""
        _require(self._checked, "replay requires successful verification")
        return self._evaluate()


@contextmanager
def capture(blocks, *, visit=0, upstream=(), cache_slots=None, max_bytes=256 * 1024**2):
    """Capture a list of adjacent blocks visited once each in the same order per step.

    visit is zero-based. Supply all pre-suffix dependencies in upstream.
    cache_slots maps each cache keyword to a list of layer IDs, one per
    block. Supports a local initialized dynamic cache with a per-layer
    update(key, value). Unsupported structures fail closed. Use a trusted
    model without concurrent forwards. The byte limit covers saved tensors.
    """
    with capture_many(
        blocks, visits=(visit,), upstream=upstream, cache_slots=cache_slots, max_bytes=max_bytes
    ) as frames:
        yield frames[visit]


@contextmanager
def capture_many(blocks, *, visits, upstream=(), cache_slots=None, max_bytes=256 * 1024**2):
    """Save multiple decode positions in one pass, under a total tensor budget.

    Each visit has independent, cloned cache snapshots. The read-only map
    becomes usable after leaving the context. Verify ALL requested positions
    before the first edit. Later steps still have the original history even
    when an earlier winner would change. Generate again to test free running.
    """
    chain = tuple(blocks)
    prior = tuple(upstream)
    requested = tuple(visits)
    _require(
        chain
        and len(set(map(id, chain + prior))) == len(chain + prior)
        and all(isinstance(m, torch.nn.Module) for m in chain + prior)
        and requested
        and all(type(v) is int and v >= 0 for v in requested)
        and len(set(requested)) == len(requested)
        and type(max_bytes) is int
        and max_bytes > 0,
        "expected distinct modules, valid visit and budget",
    )
    _require(
        {id(p) for b in chain for p in (*b.parameters(), *b.buffers())}.isdisjoint(
            id(p) for b in prior for p in (*b.parameters(), *b.buffers())
        ),
        "tied upstream state",
    )
    keys = cache_slots if cache_slots is not None else {}
    _require(
        isinstance(keys, dict)
        and all(
            type(k) is str
            and type(v) in (list, tuple)
            and len(v) == len(chain)
            and all(type(x) is int and x >= 0 for x in v)
            and len(set(v)) == len(v)
            for k, v in keys.items()
        ),
        "invalid KV slots",
    )
    normalized = {k: tuple(v) for k, v in keys.items()}
    frames = {v: Step(chain, prior, normalized, max_bytes) for v in sorted(requested)}
    left = max_bytes
    seen = [0] * len(chain)
    order = 0

    def start(i):
        def hook(layer, args, kwargs):
            nonlocal order
            _require(order == i, "unexpected block order")
            frame = frames.get(seen[i])
            if frame is not None:
                if i == 0:
                    frame._budget = left
                frame._start(i, args, kwargs)
            order = (order + 1) % len(chain)

        return hook

    def finish(i):
        def hook(layer, args, output):
            nonlocal left
            frame = frames.get(seen[i])
            if frame is not None:
                frame._finish(i, output)
                if i == len(chain) - 1:
                    left -= frame.bytes
            seen[i] += 1

        return hook

    with ExitStack() as stack:
        for i, b in enumerate(chain):
            stack.enter_context(b.register_forward_pre_hook(start(i), with_kwargs=True))
            stack.enter_context(b.register_forward_hook(finish(i)))
        yield MappingProxyType(frames)
        _require(
            len(set(seen)) == 1 and seen[0] > max(requested) and order == 0, "unbalanced visits"
        )
        for frame in frames.values():
            frame._seal()
