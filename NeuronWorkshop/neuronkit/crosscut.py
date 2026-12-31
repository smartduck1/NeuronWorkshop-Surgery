"""Reduce a large activation intervention to coordinates which differ.

At one named visit, every interchange from a fixed donor into a fixed
recipient which differs only in identical coordinates has *exactly* the
same replacement value. This holds even for signed zero when comparison
is bitwise. Group by time, head, neuron or Cartesian blocks. Repeat in
both directions. A successful repair need not reproduce the donor when
other sites also differ. Never reuse a plan on a new prefix or cache.

The reduction concerns value replacements in a pure deterministic forward.
It cannot skip necessary causal trials at distinct activations, exclude
downstream numerical variation or justify reusing a mutated model.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import torch

from .visits import Record, _config, _hooks, _read
from .graft import _require
from .coalition import design


def _bytes(t):
    return t.contiguous().view(torch.uint8).reshape(*t.shape, t.element_size())


def _match(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b))


@dataclass(frozen=True)
class Band:
    """Half-open token and flattened feature intervals at a single visit."""

    start: int
    stop: int
    first: int
    last: int

    @property
    def name(self):
        return f"t[{self.start},{self.stop}) f[{self.first},{self.last})"


@dataclass(frozen=True)
class Cut:
    """Sparse plan. bands includes only blocks with a bit difference."""

    event: str
    tokens: int
    width: int
    steps: int
    stride: int
    sites: int
    differing: int
    bands: tuple[Band, ...]
    origin: tuple
    peer: tuple

    def brief(self):
        return dict(
            event=self.event,
            positions=self.tokens,
            features=self.width,
            tokens_per_group=self.steps,
            features_per_group=self.stride,
            groups=self.sites,
            active=len(self.bands),
            identical=self.sites - len(self.bands),
            changed_values=self.differing,
        )

    def subsets(self, **kw):
        """Use coalition.explain on *measured* outcomes for the returned masks."""
        return design([b.name for b in self.bands], **kw)


def _records(origin, peer, event):
    _require(
        isinstance(origin, Record) and isinstance(peer, Record) and type(event) is str,
        "need two observed histories and a site",
    )
    origin.verify()
    peer.verify()
    _require(
        _match(origin.prefix, peer.prefix)
        and list(origin.events) == list(peer.events)
        and event in origin.events,
        "mismatched prefixes or visits",
    )
    x, y = origin.events[event], peer.events[event]
    _require(
        x.shape == y.shape
        and x.dtype == y.dtype
        and x.ndim >= 2
        and x.numel()
        and x.device == y.device
        and x.device.type == "cpu"
        and x.is_floating_point()
        and x.shape[0] == len(origin.prefix),
        "different recorded geometry",
    )
    return x, y


@torch.no_grad()
def partition(
    origin, peer, event, *, steps=1, stride=None, max_groups=65536, max_bytes=512 * 1024**2
):
    """Select only exact differences between two observed traces.

    One token per block by default, with all features together. Set
    stride=1 to count individual changed coordinates. max_groups caps
    the number of *active* blocks. max_bytes bounds major tensor
    temporaries of the comparison, excluding allocator bookkeeping.
    """
    x, y = _records(origin, peer, event)
    n = len(x)
    width = x.numel() // n
    if stride is None:
        stride = width
    _require(
        all(type(v) is int and v > 0 for v in (steps, stride, max_groups, max_bytes)),
        "invalid partitions or budget",
    )
    steps = min(steps, n)
    stride = min(stride, width)
    a = (n + steps - 1) // steps
    b = (width + stride - 1) // stride
    work = (
        (3 * x.element_size() + 2) * x.numel()
        + a * b * (steps * stride + 2)
        + 16 * min(max_groups, a * b)
    )
    _require(work <= max_bytes, "partition comparison too large")
    mask = _bytes(x).ne(_bytes(y)).any(-1).reshape(n, width)
    if n % steps or width % stride:
        grid = torch.zeros((a * steps, b * stride), dtype=torch.bool)
        grid[:n, :width] = mask
    else:
        grid = mask
    live = grid.view(a, steps, b, stride).any((1, 3))
    _require(int(live.sum()) <= max_groups, "too many active groups, increase block width")
    bands = tuple(
        Band(i * steps, min((i + 1) * steps, n), j * stride, min((j + 1) * stride, width))
        for i, j in live.nonzero().tolist()
    )
    return Cut(
        event, n, width, steps, stride, a * b, int(mask.sum()), bands, origin.stamps, peer.stamps
    )


def _parts(plan, active):
    if active is None:
        return plan.bands
    if type(active) is int:
        _require(0 <= active and active.bit_length() <= len(plan.bands), "invalid cut mask")
        if active == 0:
            return ()
        if active.bit_count() == len(plan.bands):
            return plan.bands
        active = [j for j in range(active.bit_length()) if active >> j & 1]
    _require(
        type(active) in (list, tuple)
        and all(type(i) is int and 0 <= i < len(plan.bands) for i in active)
        and len(set(active)) == len(active),
        "invalid group selection",
    )
    return tuple(plan.bands[i] for i in active)


def _apply(dest, src, chosen, plan):
    if not chosen:
        return dest.clone()
    if len(chosen) == len(plan.bands):
        return src.clone()
    value = dest.contiguous().clone()
    x = value.view(plan.tokens, -1)
    y = src.reshape(plan.tokens, -1)
    for r in chosen:
        x[r.start : r.stop, r.first : r.last] = y[r.start : r.stop, r.first : r.last]
    return value


def compose(plan, origin, peer, active=None, *, reverse=False):
    """Build a replacement on CPU. active is a bit mask or group index list.

    The recipient is origin, unless reverse=True. None selects all.
    Passing zero performs a recipient self copy.
    """
    _require(isinstance(plan, Cut) and type(reverse) is bool, "missing partition or direction")
    x, y = _records(origin, peer, plan.event)
    _require(
        plan.origin == origin.stamps
        and plan.peer == peer.stamps
        and plan.tokens == len(x)
        and plan.width * len(x) == x.numel(),
        "plan and traces disagree",
    )
    if reverse:
        x, y = y, x
    return _apply(x, y, _parts(plan, active), plan)


@torch.no_grad()
def patch(sites, run, ids, row, plan, origin, peer, active=None, *, reverse=False, offset=0):
    """Check actual recipient bits at the intervention site before transplant.

    Run with precisely the recipient network, input and settings. The
    model must be exclusively held and without a prior cache. Every call
    takes a fresh token copy. A failed trial invalidates any external state.
    """
    _require(isinstance(plan, Cut) and callable(run), "need a partition and a forward")
    value = compose(plan, origin, peer, active, reverse=reverse)
    recipient = peer if reverse else origin
    length = plan.tokens
    prefix = _config(sites, ids, row, length, offset)
    _require(_match(prefix, recipient.prefix), "recipient input changed")
    names = list(recipient.events)
    n = 0

    def replace(key, t):
        nonlocal n
        _require(n < len(names) and names[n] == key.name, "unexpected visit order")
        n += 1
        if key.name != plan.event:
            return
        actual = _read(t, ids.shape[:2], row, length, offset)
        _require(
            _match(actual.detach().cpu(), recipient.events[key.name]),
            "recipient activation drifted",
        )
        out = t.clone()
        out[row, offset : offset + length].copy_(value)
        return out

    with ExitStack() as ctx:
        _hooks(sites, ctx, replace)
        result = run(ids.clone())
    _require(n == len(names), "missing visit")
    origin.verify()
    peer.verify()
    return result
