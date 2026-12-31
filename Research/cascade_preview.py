"""Portable PyTorch preview for joint edits before and after a hidden nonlinearity.
Only PyTorch is needed. Row coordinates refer to outputs and column coordinates to inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Change:
    layer: str
    row: int
    column: int
    delta: float


class Cascade:
    """Cache fixed inputs, preactivations and baseline scores. Use independent elementwise activations."""

    @torch.no_grad()
    def __init__(self, x, first, second, activation="relu"):
        if activation not in ("relu", "gelu", "silu"):
            raise ValueError("Expected relu, gelu or silu")
        if (
            not all(isinstance(k, torch.nn.Linear) for k in (first, second))
            or x.ndim != 2
            or x.shape[1] != first.in_features
            or first.out_features != second.in_features
        ):
            raise ValueError("Expected two compatible linear maps")
        if not torch.isfinite(x).all():
            raise ValueError("Invalid features")
        self.act = {"relu": torch.relu, "gelu": F.gelu, "silu": F.silu}[activation]
        self.x = x.detach().clone()
        self.pre = first(self.x)
        self.w = second.weight.detach().clone()
        self.ref = second(self.act(self.pre))
        if not torch.isfinite(self.ref).all():
            raise ValueError("Invalid scores")

    @torch.no_grad()
    def preview(self, edits, *, linear_approximation=False):
        """Forecast a simultaneous edit. Column -1 is an additive bias. Repeated coordinates sum."""
        import math

        layer_sizes = {"in": (self.pre.shape[1], self.x.shape[1]), "out": self.w.shape}
        touched = set()
        edits = list(edits)
        for e in edits:
            if e.layer not in layer_sizes or not math.isfinite(e.delta):
                raise ValueError("Unknown layer or invalid delta")
            n, m = layer_sizes[e.layer]
            if not (
                isinstance(e.row, int)
                and isinstance(e.column, int)
                and 0 <= e.row < n
                and -1 <= e.column < m
            ):
                raise ValueError("Edit outside module")
            if e.layer == "in":
                touched.add(e.row)
            elif e.column >= 0:
                touched.add(e.column)
        ids = sorted(touched)
        remap = {t: j for j, t in enumerate(ids)}
        pre = self.pre[:, ids]
        w = self.w[:, ids]
        inc = torch.zeros_like(pre)
        out = torch.zeros_like(w)
        bias = self.ref.new_zeros(self.ref.size(1))
        for e in edits:
            if e.layer == "in":
                inc[:, remap[e.row]] += e.delta * (
                    self.x[:, e.column] if e.column >= 0 else 1.0
                )
            elif e.column == -1:
                bias[e.row] += e.delta
            else:
                out[e.row, remap[e.column]] += e.delta
        old = self.act(pre)
        if linear_approximation:
            if self.act is not torch.relu:
                raise ValueError("Linear control requires ReLU")
            dh = inc * (pre > 0)
            preout = old
        else:
            preout = self.act(pre + inc)
            dh = preout - old
        # Include changes in activation state AND interaction between the two weight deltas.
        score = self.ref + dh @ w.T + preout @ out.T + bias
        if not torch.isfinite(score).all():
            raise ValueError("Nonfinite forecast")
        return score

    @torch.no_grad()
    def inspect(self, edits, targets=None):
        out = self.preview(edits)
        a = self.ref.argmax(1)
        b = out.argmax(1)
        result = {"changed": (a != b).nonzero().flatten().tolist(), "after": b}
        if targets is not None:
            if (
                targets.shape != a.shape
                or targets.dtype != torch.long
                or (targets < 0).any()
                or (targets >= out.shape[1]).any()
            ):
                raise ValueError("Expected one valid class per example")
            result.update(
                losses=((a == targets) & (b != targets)).nonzero().flatten().tolist(),
                wins=((a != targets) & (b == targets)).nonzero().flatten().tolist(),
            )
        return result
