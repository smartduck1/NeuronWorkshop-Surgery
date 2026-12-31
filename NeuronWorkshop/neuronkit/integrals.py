"""Compile approximate conserved quantities of finite-order weight maps.

For an exact orthogonal action T with T**p = I, the mean of the first
p powers is the orthogonal projection onto its fixed subspace. This is
the cyclic Reynolds operator. A temporal difference from any sequence
x[t]=b+T**t(f) therefore has zero projection. The converse is false.
Use a violation to challenge a proposed movement or symmetry.

No dense operator on flattened scenes is formed. Detect closure from
both factors jointly to handle the simultaneous sign ambiguity. Compile
the sum as a shorter sum of Kronecker products using small SVDs.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn
from .bilateral import Transition
from .object_store import require
from .stateflow import _tensor
from .systems import finite


def _powers(l, r, limit, tolerance):
    link = torch.eye(len(l), dtype=l.dtype)
    right = torch.eye(len(r), dtype=r.dtype)
    lefts = []
    rights = []
    for _ in range(limit):
        lefts.append(link)
        rights.append(right)
        link = link @ l
        right = right @ r
        # Separately bound the two possible common signs. Operator norm
        # of each deviation gives an upper bound for the product error.
        sign = 1.0 if float(torch.trace(link)) >= 0.0 else -1.0
        err_l = float((link - sign * lefts[0]).norm())
        err_r = float((right - sign * rights[0]).norm())
        bound = err_l + err_r + err_l * err_r
        if bound <= tolerance:
            return torch.stack(lefts), torch.stack(rights), bound
    raise ValueError("no sufficiently closed cycle found")


def _compress(left, right, relative):
    p, h, _ = left.shape
    w = right.size(1)
    x = left.flatten(1).T.contiguous()
    y = right.flatten(1).T.contiguous()
    u, a = torch.linalg.qr(x, mode="reduced")
    v, b = torch.linalg.qr(y, mode="reduced")
    g, s, t = torch.linalg.svd((a @ b.T) / p, full_matrices=False)
    total = s.norm()
    require(finite(total) and finite(s), "nonfinite invariant map")
    # Keep at least one term. Never discard more than a relative
    # Frobenius budget. The stored operator may add rounding error.
    suffix = s.square().flip(0).cumsum(0).flip(0).sqrt()
    rank = max(1, int((suffix > relative * total).sum()))
    e = s[:rank].sqrt()
    a = ((u @ g[:, :rank]) * e).T.reshape(rank, h, h)
    b = ((v @ t[:rank].T) * e).T.reshape(rank, w, w)
    residual = float(s[rank:].norm())
    return a, b, rank, residual, float(total)


@dataclass(frozen=True)
class Conservation:
    projection: nn.Module
    diagnostics: tuple


class Fixed(nn.Module):
    """Project [batch,sites,channels] using one learned map per row."""

    def __init__(self, left, right):
        super().__init__()
        require(
            _tensor(left, 4)
            and _tensor(right, 4)
            and left.shape[:2] == right.shape[:2]
            and left.size(2) == left.size(3)
            and right.size(2) == right.size(3)
            and left.device == right.device
            and left.dtype == right.dtype
            and left.dtype in (torch.float32, torch.float64),
            "bad invariant factors",
        )
        self.register_buffer("left", left.contiguous().detach().clone())
        self.register_buffer("right", right.contiguous().detach().clone())
        self.eval()

    def forward(self, x, slot, *, max_bytes=256 * 1024**2):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and len(x) > 0
            and x.shape[1:] == (self.left.size(2), self.right.size(2))
            and x.dtype == self.left.dtype == self.right.dtype
            and x.dtype in (torch.float32, torch.float64)
            and isinstance(slot, torch.Tensor)
            and slot.shape == (len(x),)
            and slot.dtype == torch.long
            and slot.device == x.device == self.left.device
            and type(max_bytes) is int,
            "invalid invariant input or selector",
        )
        n, h, w = x.shape
        require(
            max_bytes >= x.element_size() * n * self.left.size(1) * (h * h + w * w + 5 * h * w),
            "invariant activation budget exceeded",
        )
        require(bool(((slot >= 0) & (slot < len(self.left))).all()), "invalid invariant index")
        with torch.autocast(x.device.type, enabled=False):
            l = self.left.index_select(0, slot)
            r = self.right.index_select(0, slot)
            return (l @ x[:, None] @ r).sum(1)

    def split(self, x, slot, *, max_bytes=256 * 1024**2):
        """Return invariant and varying components in the original space."""
        mean = self(x, slot, max_bytes=max_bytes)
        return mean, x - mean


@torch.no_grad()
def compile_fixed(
    bank,
    *,
    period=32,
    tolerance=1.0e-4,
    relative=1.0e-6,
    storage=torch.float32,
    max_bytes=512 * 1024**2,
):
    """Find near periods from learned orthogonal actions and compress them.

    The closure bound is a per-action upper estimate in the working
    double precision. The compression estimate is relative to measured
    powers before storage. Recheck on actual deployment activations.
    """
    require(
        type(bank) is Transition
        and bank.left.device.type == bank.right.device.type == "cpu"
        and bank.left.dtype in (torch.float32, torch.float64)
        and type(period) is int
        and 1 <= period <= 1024
        and all(
            type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 0.1
            for v in (tolerance, relative)
        )
        and storage in (torch.float32, torch.float64)
        and type(max_bytes) is int,
        "bad closure settings",
    )
    k, h, _ = bank.left.shape
    w = bank.right.size(1)
    require(
        max_bytes >= 8 * ((4 * k + 20) * period * (h * h + w * w) + 24 * period**2),
        "invariant compilation budget exceeded",
    )
    actions = []
    reports = []
    for i in range(k):
        l, r = bank.left[i].double(), bank.right[i].double()
        x, y, closure = _powers(l, r, period, tolerance)
        a, b, rank, residual, total = _compress(x, y, relative)
        ua = a.to(storage)
        ub = b.to(storage)
        ea = (ua.double() - a).flatten(1).norm(dim=1)
        eb = (ub.double() - b).flatten(1).norm(dim=1)
        error = (ea * b.flatten(1).norm(dim=1) + eb * a.flatten(1).norm(dim=1) + ea * eb).sum()
        actions.append((ua, ub))
        reports.append(
            dict(
                action=i,
                period=len(x),
                closure=closure,
                terms=rank,
                average_norm=total,
                discarded=residual,
                storage_error_bound=float(error),
                estimated_rank=round(total**2),
            )
        )
    count = max(r["terms"] for r in reports)
    left = torch.zeros(k, count, h, h, dtype=storage)
    right = torch.zeros(k, count, w, w, dtype=storage)
    for i, (a, b) in enumerate(actions):
        left[i, : len(a)] = a
        right[i, : len(b)] = b
    return Conservation(Fixed(left, right), tuple(reports))
