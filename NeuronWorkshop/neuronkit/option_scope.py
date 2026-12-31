"""Check which additional channels wake when stored weights are changed.

Supply *realized* post-activation signals at each allowed setting, including
storage precision effects. Each variable may affect only its own column,
before any shared computation. Extra effects on other positions, the
upstream representation or normalization prior to this cut invalidate
this factorization. Keep a separate full replay for mixed settings.
"""

from __future__ import annotations
from dataclasses import dataclass
from .scope_grid import _cpu, plan
from .object_store import require
from .systems import finite
import torch
from torch import nn


@dataclass(frozen=True)
class Scan:
    active: torch.Tensor
    changes: torch.Tensor
    waking: torch.Tensor
    disappearing: torch.Tensor
    first_change: torch.Tensor
    first_wake: torch.Tensor
    report: dict

    def schedule(self, **settings):
        """Use every bitwise difference, including a change in the sign of zero."""
        return plan(self.changes, self.report["levels"], **settings)


@torch.no_grad()
def scan(bank, *, max_bytes=512 * 1024**2):
    """Analyze [levels, cases, ..., channels] on CPU. Level zero is the parent.

    For each case and channel, record if any element changed, and if an
    element went from zero to nonzero or back. This still counts waking
    elements in a channel already active at a different token.
    """
    require(
        _cpu(bank)
        and bank.is_floating_point()
        and bank.ndim >= 3
        and 2 <= len(bank) <= 512
        and type(max_bytes) is int
        and 32 * bank.numel() + 256 * bank[0].size(0) * bank.size(-1) <= max_bytes
        and finite(bank),
        "need finite level-by-case signals within budget",
    )
    size, n, width = len(bank), bank.size(1), bank.size(-1)
    zero = bank[0].reshape(n, -1, width)
    lit = zero != 0.0
    active = lit.any(1)
    changed = torch.full((n, width), -1, dtype=torch.int64)
    start = changed.clone()
    off = torch.zeros_like(active)

    def bytes_of(t):
        # Flatten and clone before changing dtype. A singleton final
        # dimension may have non-unit stride even after contiguous().
        raw = t.reshape(-1).clone(memory_format=torch.contiguous_format)
        return raw.view(torch.uint8).reshape(n, -1, width, t.element_size())

    reference = bytes_of(zero)
    detail = []
    for i in range(1, size):
        q = bank[i].reshape_as(zero)
        moved = (bytes_of(q) != reference).any(-1).any(1)
        now = q != 0.0
        wake = (now & ~lit).any(1)
        sleep = (~now & lit).any(1)
        off |= sleep
        start[(start < 0) & wake] = i
        changed[(changed < 0) & moved] = i
        detail.append(
            dict(
                level=i,
                woke=int(wake.sum()),
                fell=int(sleep.sum()),
                affected=int(moved.sum()),
                max_joint=int((changed >= 0).sum(1).max()),
            )
        )
    moves = changed >= 0
    waking = start >= 0
    info = dict(
        levels=size,
        cases=n,
        channels=width,
        baseline=int(active.sum()),
        ever_changed=int(moves.sum()),
        waking=int(waking.sum()),
        missing_if_baseline=int((moves & ~active).sum()),
        disappearing=int(off.sum()),
        max_initial=int(active.sum(1).max()),
        max_joint=int(moves.sum(1).max()),
        by_level=detail,
    )
    return Scan(active, moves, waking, off, changed, start, info)


class Scale(nn.Module):
    """One positive constant per new unit, after the stored activation product.

    Install inside coexist.Merge. Zero activity stays zero. A nonzero
    activity cannot silently disappear. This is a new, static linear
    operation. It need not round like folded low-precision weights.
    """

    def __init__(self, coefficients):
        super().__init__()
        require(
            isinstance(coefficients, torch.Tensor)
            and coefficients.ndim == 1
            and coefficients.numel()
            and coefficients.is_floating_point()
            and finite(coefficients)
            and bool(((coefficients >= 1.0) & (coefficients <= 1.0e4)).all()),
            "provide positive gains from one through 10000",
        )
        self.register_buffer("weight", coefficients.detach().float().clone().contiguous())
        self.eval()

    def forward(self, earlier, incoming, columns):
        require(
            isinstance(incoming, torch.Tensor)
            and incoming.dtype == torch.float32
            and self.weight.dtype == torch.float32
            and incoming.ndim >= 2
            and incoming.numel()
            and incoming.device == self.weight.device
            and incoming.size(-1) == len(self.weight)
            and bool(((self.weight >= 1.0) & (self.weight <= 1.0e4)).all()),
            "wrong scaling or changed shape",
        )
        y = incoming * self.weight
        require(
            finite(y) and not bool(((incoming != 0.0) & (y == 0.0)).any()),
            "gain overflow or lost channel",
        )
        return y
