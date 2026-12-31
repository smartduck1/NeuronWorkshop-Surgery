"""Bounded suffix rehearsal at a coexist.Merge site.

Capture the actual extended MLP once and reuse its incoming activations
for alternate policies or downstream weights. Preserve batch shape. Blank
the cut if the inputs, gates, sensor state, positions or upstream weights
change. The context key must cover all of those dependencies. A rehearsal
is a local hypothesis until validated on a complete forward pass.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import torch
from .coexist import Merge
from .tiles import TiledMLP
from .gqa import _Split
from .object_store import require
from .systems import finite


def _valid(block):
    return (
        isinstance(block, TiledMLP)
        and isinstance(getattr(block, "coexist", None), Merge)
        and (
            isinstance(block.original.down_proj, _Split)
            and block.original.down_proj.axis == 1
            and all(not m.training for m in block.modules())
        )
    )


def _bytes(x):
    return x.numel() * x.element_size()


@dataclass(frozen=True)
class Cut:
    context: str
    state: torch.Tensor
    earlier: torch.Tensor
    added: torch.Tensor
    adjacent: torch.Tensor
    versions: tuple

    def memory(self):
        return sum(_bytes(x) for x in (self.state, self.earlier, self.added, self.adjacent))

    def play(self, block, context, *, merge=None, max_bytes=512 * 1024**2):
        """Replay the layer output only. Transfer one stored batch at a time."""
        require(_valid(block) and context == self.context, "changed context or incompatible layer")
        x, a, b, c = self.state, self.earlier, self.added, self.adjacent
        part = block.original
        read = part.down_proj
        shape = x.shape[:-1]
        require(
            self.versions == tuple(z._version for z in (x, a, b, c))
            and all(z.shape[:-1] == shape for z in (a, b, c))
            and a.shape[-1] == read.split
            and b.shape[-1] + read.split == read.in_features
            and x.shape[-1] == read.out_features
            and x.dtype == read.weight.dtype
            and c.shape[-1] == block.down_proj.in_features,
            "changed cut or geometry",
        )
        choice = block.coexist if merge is None else merge
        require(
            isinstance(choice, Merge)
            and not choice.training
            and choice.old == block.coexist.old
            and type(max_bytes) is int
            and max_bytes >= 12 * self.memory(),
            "need compatible eval merge and sufficient activation memory",
        )
        device = read.weight.device
        a, b, c = (z.to(device, copy=True) for z in (a, b, c))
        a, b = choice(a, b, read.weight)
        v = a.square().sum(-1, keepdim=True) + c.square().sum(-1, keepdim=True)
        v = v + b.square().sum(-1, keepdim=True)
        denom = torch.rsqrt(v + part.ffn_sub_norm.eps)
        return read((torch.cat((a, b), -1) * denom).to(x.dtype)) + block.down_proj(
            (c * denom).to(x.dtype)
        )


@contextmanager
def capture(block, context, *, max_bytes=512 * 1024**2):
    """Return a list populated after each completed MLP visit. Copies reside on CPU.

    Use the same order of independent calls for suffix replay. The budget
    covers retained activations, excluding model parameters and any caller
    graph. Captured internal signals can contain sensitive information.
    """
    require(
        _valid(block)
        and type(context) is str
        and context
        and type(max_bytes) is int
        and max_bytes >= 1,
        "invalid coexist cut",
    )
    pending = {}
    rows = []
    used = 0

    def save(key, z):
        nonlocal used
        require(
            key not in pending
            and isinstance(z, torch.Tensor)
            and z.ndim >= 2
            and z.numel() > 0
            and z.is_floating_point()
            and z.layout == torch.strided
            and not z.is_meta
            and used + _bytes(z) <= max_bytes,
            "cut budget exhausted or repeated stage",
        )
        with torch.inference_mode(False):
            x = z.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        require(finite(x), "nonfinite recorded activity")
        used += _bytes(x)
        pending[key] = x

    def first(m, args):
        require(not pending and len(args) == 1, "need one unambiguous input")
        save("x", args[0])

    def joint(m, args):
        require("x" in pending and len(args) == 3, "missing merge input")
        save("a", args[0])
        save("b", args[1])

    def side(m, args, out):
        require("a" in pending, "adjacent branch arrived too early")
        save("c", out.float())

    def finish(m, args, out):
        if out is None:
            pending.clear()
            return
        require(len(pending) == 4, "incomplete activation capture")
        values = tuple(pending[k] for k in "xabc")
        rows.append(Cut(context, *values, tuple(v._version for v in values)))
        pending.clear()

    with ExitStack() as scope:
        scope.enter_context(block.register_forward_pre_hook(first))
        scope.enter_context(block.coexist.register_forward_pre_hook(joint))
        scope.enter_context(block.activity.register_forward_hook(side))
        scope.enter_context(block.register_forward_hook(finish, always_call=True))
        yield rows
