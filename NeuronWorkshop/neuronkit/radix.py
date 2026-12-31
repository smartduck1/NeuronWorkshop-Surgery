"""Bounded base-B arithmetic compiled into a frozen network.

A research primitive for transplanting an *engineered* computation.
Runtime kernels are affine maps, products and clipped linear units.
No string input, answer table, host logits or discrete operand decoding.
The carry weights program the algorithm. They do not demonstrate
discovery of arithmetic by the host model. Run in float32.

Input shape [...,3,width], unsigned least-significant column first.
Control shape [...,4] for add, subtract, multiply, then scale. Activate
one of the first three. The fourth optionally multiplies an earlier
sum or difference by input three. Single products use inputs one and
two. Zero all inputs for an idle circuit. See check and Cell.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .systems import finite


def sat(x):
    return x.clamp(0.0, 1.0)


def tent(x):
    return sat(1.0 - x.abs())


def _domain(width, base):
    require(
        type(width) is int
        and type(base) is int
        and width >= 1
        and 2 <= base <= 16
        and width <= 12
        and 2 * base**width <= 2**23,
        "choose a radix and width with exact single-precision sign comparison",
    )


def _shapes(x, op, width):
    require(
        isinstance(x, torch.Tensor)
        and isinstance(op, torch.Tensor)
        and x.ndim >= 2
        and x.shape[-2:] == (3, width)
        and x.numel()
        and op.shape == x.shape[:-2] + (4,)
        and op.device == x.device
        and x.dtype == op.dtype == torch.float32,
        "invalid columns or control geometry",
    )


def check(x, op, *, base=10):
    """Offline preflight for active samples. Use zero controls for idle outside this test."""
    require(isinstance(x, torch.Tensor) and x.ndim >= 2, "need numeric columns")
    width = x.size(-1)
    _domain(width, base)
    _shapes(x, op, width)
    require(
        finite(x)
        and finite(op)
        and x.amin() >= 0
        and x.amax() < base
        and (x == x.round()).all()
        and ((op == 0) | (op == 1)).all()
        and (op[..., :3].sum(-1) == 1).all()
        and ((op[..., 2] + op[..., 3]) <= 1).all(),
        "need unsigned digits and one supported operation per sample",
    )


@dataclass(frozen=True)
class Cell:
    columns: torch.Tensor
    negative: torch.Tensor
    carries: torch.Tensor


class Carry(nn.Module):
    """Shared clipping units with an exact floor on bounded integers.

    With columns in [-limit*base+limit,limit*base-limit], incoming
    carries are bounded by limit. Each step uses identical weights.
    The caller allocates a final zero column for a potential overflow.
    Inspect the last carry on the full panel.
    """

    def __init__(self, base, limit):
        super().__init__()
        require(
            type(base) is int and 2 <= base <= 16 and type(limit) is int and 1 <= limit <= 512,
            "invalid carry dimensions",
        )
        # C thresholds below or at zero, C above zero. Count above the
        # steps and subtract C. At -1 the count is C-1 even in base 2.
        self.register_buffer(
            "thresholds", torch.arange(1 - limit, limit + 1, dtype=torch.float32) * base - 1.0
        )
        self.register_buffer("merge", torch.tensor([1.0, -float(base)]))
        self.offset = limit
        self.eval()

    def forward(self, columns):
        carry = torch.zeros_like(columns[..., :1])
        outputs = []
        trace = []
        for raw in columns.split(1, dim=-1):
            x = raw + carry
            step = sat(x - self.thresholds)
            carry = step.sum(-1, keepdim=True) - self.offset
            outputs.append(F.linear(torch.cat([x, carry], -1), self.merge[None, :]))
            trace.append(carry)
        return torch.cat(outputs, -1), torch.cat(trace, -1)


class Radix(nn.Module):
    """A bounded signed intermediate state with independently testable stages."""

    def __init__(self, width=3, base=10):
        super().__init__()
        _domain(width, base)
        self.base = base
        self.width = width
        self.size = 2 * width + 1
        self.register_buffer(
            "sign_read", -torch.tensor([base**i for i in range(width)], dtype=torch.float32)
        )
        self.register_buffer("unit", F.one_hot(torch.tensor(0), num_classes=width).float())
        # Linear anti-diagonal pooling of bilinear cells. No per-answer parameters.
        ids = torch.arange(width + 1)[:, None] + torch.arange(width)[None, :]
        self.register_buffer(
            "columns", F.one_hot(ids.flatten(), num_classes=self.size).T.float().contiguous()
        )
        self.first = Carry(base, 2)
        self.second = Carry(base, width * (base - 1))
        self.eval()

    def stage(self, x, control):
        _shapes(x, control, self.width)
        require(
            self.sign_read.dtype == torch.float32 and self.sign_read.device == x.device,
            "need float32 circuit on input device",
        )
        with torch.autocast(x.device.type, enabled=False):
            a, b, c = x.unbind(-2)
            plus, minus, product, scale = control.split(1, -1)
            initial = a + b * (plus - minus)
            negative = sat(F.linear(initial, self.sign_read[None, :]))
            signed = initial * (1.0 - 2.0 * negative)
            digits, trace = self.first(F.pad(signed, (0, 1)))
            factor = b * product + c * scale + self.unit * (plus + minus - scale)
        return Cell(digits, negative, trace), factor

    def finish(self, state, factor):
        require(
            isinstance(state, Cell)
            and isinstance(state.columns, torch.Tensor)
            and isinstance(state.negative, torch.Tensor)
            and isinstance(factor, torch.Tensor)
            and state.columns.ndim >= 1
            and state.columns.size(-1) == self.width + 1
            and factor.shape == state.columns.shape[:-1] + (self.width,)
            and state.negative.shape == factor[..., :1].shape
            and state.columns.device
            == state.negative.device
            == factor.device
            == self.columns.device
            and state.columns.dtype
            == state.negative.dtype
            == factor.dtype
            == self.columns.dtype
            == torch.float32,
            "wrong intermediate state or factor",
        )
        with torch.autocast(factor.device.type, enabled=False):
            pairs = state.columns.unsqueeze(-1) * factor.unsqueeze(-2)
            convolved = F.linear(pairs.flatten(-2), self.columns)
            digits, trace = self.second(convolved)
            sign = state.negative * sat(digits.sum(-1, keepdim=True))
        return Cell(digits, sign, trace)

    def forward(self, x, control):
        return self.finish(*self.stage(x, control))


class Places(nn.Module):
    """A neural place selector for speech, digit or other output pathways.

    Input is a completed Cell and an aligned zero-based position field.
    Output is a vector of base magnitude channels, a negative channel and
    an end channel. It has no vocabulary mapping. Later slots stay dark.
    """

    def __init__(self, size, base=10):
        super().__init__()
        require(
            type(base) is int and type(size) is int and 2 <= base <= 16 and 1 <= size <= 32,
            "bad channel counts",
        )
        self.register_buffer("high", torch.tril(torch.ones(size, size)).T.contiguous())
        self.register_buffer("values", torch.arange(base, dtype=torch.float32))
        self.register_buffer("minimum", F.one_hot(torch.tensor(0), num_classes=size).float())
        self.eval()

    def forward(self, cell, position):
        require(
            isinstance(cell, Cell)
            and isinstance(position, torch.Tensor)
            and isinstance(cell.columns, torch.Tensor)
            and cell.columns.ndim >= 1
            and cell.columns.size(-1) == len(self.high)
            and isinstance(cell.negative, torch.Tensor)
            and position.shape == cell.negative.shape == cell.columns[..., :1].shape
            and position.dtype
            == cell.columns.dtype
            == cell.negative.dtype
            == self.values.dtype
            == torch.float32
            and position.device
            == cell.columns.device
            == cell.negative.device
            == self.values.device,
            "unaligned cell or positions",
        )
        with torch.autocast(position.device.type, enabled=False):
            digits = cell.columns
            sign = cell.negative
            used = sat(F.linear(digits, self.high) + self.minimum)
            # For each occupied place count the non-leading positions above.
            slot = F.linear(used, self.high) - 1.0 + sign
            read = tent(slot - position) * used
            code = tent(digits.unsqueeze(-1) - self.values)
            content = (read.unsqueeze(-1) * code).sum(-2)
            minus = sign * tent(position)
            end = tent(position - sign - used.sum(-1, keepdim=True))
            return torch.cat([content, minus, end], -1)
