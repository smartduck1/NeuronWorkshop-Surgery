"""Trace one token prefix through a full model, across batches and recurrent visits.

Useful when the same input passes at one batch size but fails at another.
Observe the first numerical change. Transfer just one state at a time and
re-run both directions, with self transfers. The trace is diagnostic and
must never be installed as an inference-time answer source.
"""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from collections import Counter
import torch
from torch import nn
from .graft import _require
from .systems import finite


def _tag(t):
    return id(t), t._version, t.data_ptr(), t.shape, t.stride(), t.dtype, t.device


@dataclass(frozen=True)
class Visit:
    site: str
    number: int
    side: str

    @property
    def name(self):
        return f"{self.site}@{self.number}.{self.side}"


@dataclass(frozen=True)
class Record:
    prefix: torch.Tensor
    events: dict[str, torch.Tensor]
    stamps: tuple

    def verify(self):
        _require(self.stamps == _tags(self.prefix, self.events), "trace was modified")

    def __getitem__(self, key):
        self.verify()
        return self.events[key].clone()


def _tags(tokens, values):
    return (_tag(tokens), tuple((k, _tag(v)) for k, v in values.items()))


def _config(sites, ids, row, length, offset=0):
    _require(
        isinstance(sites, dict)
        and sites
        and all(
            type(name) is str
            and name
            and "@" not in name
            and type(pair) is tuple
            and len(pair) == 2
            and isinstance(pair[0], nn.Module)
            and not pair[0].training
            and pair[1] in ("in", "out", "both")
            for name, pair in sites.items()
        )
        and len({id(m) for m, _ in sites.values()}) == len(sites),
        "provide distinct named eval modules and sides",
    )
    _require(
        isinstance(ids, torch.Tensor)
        and ids.layout == torch.strided
        and not ids.is_meta
        and (
            (ids.dtype == torch.long and ids.ndim == 2)
            or (ids.ndim == 3 and ids.is_floating_point() and finite(ids))
        )
        and type(row) is int
        and 0 <= row < len(ids)
        and type(length) is int
        and type(offset) is int
        and offset >= 0
        and 0 < length <= ids.size(1) - offset,
        "bad row or prefix length",
    )
    with torch.inference_mode(False):
        return ids[row, offset : offset + length].detach().to("cpu", copy=True)


def _read(t, shape, row, length, offset=0):
    _require(
        isinstance(t, torch.Tensor)
        and t.is_floating_point()
        and t.ndim >= 3
        and t.shape[:2] == shape,
        "need dense batch, token, feature activations",
    )
    return t[row, offset : offset + length]


def _capture(t):
    with torch.inference_mode(False):
        a = t.detach().to("cpu", copy=True)
        _require(finite(a), "invalid recorded state")
        return a


def _hooks(sites, stack, action):
    runs = Counter()

    def hook(name, side):
        def observe(module, args, *out):
            runs[name, side] += 1
            event = Visit(name, runs[name, side], side)
            if side == "in":
                _require(len(args) > 0, "need a positional tensor input")
                replacement = action(event, args[0])
                return None if replacement is None else (replacement, *args[1:])
            value = out[0]
            if type(value) is tuple:
                _require(value, "empty output")
                replacement = action(event, value[0])
                return None if replacement is None else (replacement, *value[1:])
            return action(event, value)

        return observe

    for name, (m, side) in sites.items():
        if side != "out":
            stack.enter_context(m.register_forward_pre_hook(hook(name, "in")))
        if side != "in":
            stack.enter_context(m.register_forward_hook(hook(name, "out")))
    return runs


@torch.no_grad()
def trace(sites, run, ids, row, length, *, offset=0, max_bytes=256 * 1024**2):
    """Return (run(ids), Record). Uses a copy of ids. No generation cache.

    Supply {site: (eval_module, "in"|"out"|"both")}. The first positional
    argument or first output must be [batch, tokens, ...] with the same
    token layout as ids. Pass long [batch, tokens] ids or the actual finite
    floating [batch, tokens, width] input embeddings. A plain tuple output
    may contain other values.
    length is a count. offset skips leading padding. Only that row and prefix
    are recorded. max_bytes limits the saved tensor data on CPU.
    """
    prefix = _config(sites, ids, row, length, offset)
    _require(callable(run) and type(max_bytes) is int and max_bytes > 0, "invalid runner or budget")
    events = {}
    used = prefix.numel() * prefix.element_size()

    def observe(event, t):
        nonlocal used
        a = _read(t, ids.shape[:2], row, length, offset)
        used += a.numel() * a.element_size()
        _require(used <= max_bytes, "trace budget exhausted")
        events[event.name] = _capture(a)

    with ExitStack() as stack:
        ran = _hooks(sites, stack, observe)
        result = run(ids.clone())
    _require(all(ran[name, "in"] or ran[name, "out"] for name in sites), "a site was never visited")
    return result, Record(prefix, events, _tags(prefix, events))


@torch.no_grad()
def swap(sites, run, ids, row, source, event, *, positions=None, offset=0):
    """Replay one event, transferring a recorded prefix or selected positions.

    Uses an activation copy. Requires the same input tokens, event order,
    precision and feature geometry. Batch size, row position, padding and
    suffix length may differ. Set offset to skip leading padding on the
    recipient. Positions are distinct zero-based indices within the prefix.
    For truly paired tests also match masks, model state and any other inputs.
    """
    _require(isinstance(source, Record) and callable(run), "invalid record or runner")
    source.verify()
    length = len(source.prefix)
    tokens = _config(sites, ids, row, length, offset)
    _require(
        tokens.dtype == source.prefix.dtype
        and torch.equal(tokens, source.prefix)
        and event in source.events,
        "wrong prefix or event",
    )
    order = list(source.events)
    pos = None
    if positions is not None:
        items = list(positions)
        _require(
            items
            and all(type(x) is int and 0 <= x < length for x in items)
            and len(set(items)) == len(items),
            "bad token selection",
        )
        pos = torch.tensor(items, dtype=torch.long)
    n = 0

    def intervene(point, t):
        nonlocal n
        _require(n < len(order) and order[n] == point.name, "call order changed")
        n += 1
        if point.name != event:
            return
        old = _read(t, ids.shape[:2], row, length, offset)
        new = source.events[event]
        _require(old.shape == new.shape and old.dtype == new.dtype, "incompatible transfer")
        _require(finite(old) and finite(new), "nonfinite transfer")
        result = t.clone()
        if pos is None:
            result[row, offset : offset + length].copy_(new)
        else:
            result[row, pos.to(result.device) + offset] = new[pos].to(result.device)
        return result

    with ExitStack() as stack:
        _hooks(sites, stack, intervene)
        result = run(ids.clone())
    _require(n == len(order), "missing event after transfer")
    source.verify()
    return result


@torch.no_grad()
def differences(a, b, *, atol=0.0):
    """All matched event changes in execution order. No attribution by itself."""
    import math

    _require(
        isinstance(a, Record)
        and isinstance(b, Record)
        and type(atol) in (int, float)
        and math.isfinite(atol)
        and atol >= 0,
        "invalid traces or tolerance",
    )
    a.verify()
    b.verify()
    _require(
        a.prefix.dtype == b.prefix.dtype
        and torch.equal(a.prefix, b.prefix)
        and list(a.events) == list(b.events),
        "unmatched records",
    )
    first = None
    fields = {}
    for name, x in a.events.items():
        y = b.events[name]
        _require(x.shape == y.shape and x.dtype == y.dtype, "incompatible observations")
        distance = (x.double() - y.double()).abs().flatten(1)
        _require(finite(distance), "difference overflow")
        moved = distance > atol
        peak = distance.amax(1)
        changed = moved.any(1).nonzero().flatten().tolist()
        if changed and first is None:
            first = name
        fields[name] = dict(
            elements=int(moved.sum()),
            tokens=changed,
            maximum=float(peak.max()),
            peak_token=int(peak.argmax()) if changed else None,
        )
    return dict(first=first, events=fields, tokens=len(a.prefix), atol=atol)
