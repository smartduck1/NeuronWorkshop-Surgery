"""Learn dissipative actions and compose them with reversible motion.

Use an operator-norm constraint, never an inverse, for information loss.
The fit assumes the feature axis is unchanged. To learn a channel
operator instead, transpose the input and output features and transpose
the resulting spatial matrix when assembling the acting pair.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn

from .bilateral import Transition
from .stateflow import _tensor
from .object_store import require
from .systems import finite


class Bounded(Transition):
    """Like Transition, allows singular or contractive operators on both axes.

    The norm bound is tested at construction in storage precision up to
    a small tolerance. A very long simulation still needs drift controls.
    """

    def __init__(self, left, right):
        nn.Module.__init__(self)
        require(
            _tensor(left, 3)
            and _tensor(right, 3)
            and len(left) == len(right)
            and all(t.size(1) == t.size(2) for t in (left, right))
            and left.dtype == right.dtype
            and left.dtype in (torch.float32, torch.float64)
            and left.device == right.device,
            "incompatible factors",
        )
        for name, t in [("left", left), ("right", right)]:
            value = t.detach().clone().contiguous()
            singular = torch.linalg.svdvals(value.double())
            require(finite(singular) and singular.amax() <= 1.0 + 1.0e-6, "expanding operator")
            self.register_buffer(name, value)
        self.events = nn.Identity()
        self.states = nn.Identity()
        self.eval()

    @classmethod
    def join(cls, *units):
        """Index actions in the order of the supplied learned cells."""
        require(
            units
            and all(
                isinstance(m, Transition)
                and m.left.shape[1:] == units[0].left.shape[1:]
                and m.right.shape[1:] == units[0].right.shape[1:]
                and m.left.device == units[0].left.device
                and m.left.dtype == units[0].left.dtype
                for m in units
            ),
            "mismatched transfer operations",
        )
        return cls(torch.cat([m.left for m in units]), torch.cat([m.right for m in units]))


def _bound(t):
    u, s, v = torch.linalg.svd(t, full_matrices=False)
    return (u * s.clamp_max(1.0)) @ v


@dataclass(frozen=True)
class Fit:
    cell: Bounded
    report: dict


@torch.no_grad()
def learn(
    previous,
    event,
    subsequent,
    *,
    independent=False,
    ridge=1.0e-5,
    iterations=32,
    storage=torch.float32,
    max_bytes=512 * 1024**2,
):
    """Fit L[j] X on observed pairs of matrices, without flattening sites.

    With independent=True sites can attenuate independently but cannot
    mix. The dense spatial fit uses projected gradient on a convex set.
    Its per-action dual gap bounds excess regularized mean squared loss
    in real arithmetic. Rounding and held-out error are separate checks.
    """
    require(
        _tensor(previous, 3)
        and _tensor(subsequent, 3)
        and previous.shape == subsequent.shape
        and isinstance(event, torch.Tensor)
        and event.shape == (len(previous),)
        and event.dtype == torch.long
        and event.device == previous.device == subsequent.device
        and event.min() == 0
        and event.max() < len(previous)
        and type(independent) is bool
        and type(iterations) is int
        and 0 <= iterations <= 4096
        and type(ridge) in (float, int)
        and math.isfinite(ridge)
        and 0 < ridge <= 1
        and storage in (torch.float32, torch.float64)
        and type(max_bytes) is int,
        "invalid contraction trial",
    )
    n, p, q = previous.shape
    counts = event.bincount()
    k = len(counts)
    need = 8 * (9 * int(counts.max()) * p * q + (18 + 5 * k) * p * p + 5 * k * q * q + 5 * n)
    require(
        max_bytes >= need and counts.min() >= 2,
        "missing examples or excessive contraction workspace",
    )
    programs = []
    info = []
    for j in range(k):
        a = previous[event == j].double().transpose(0, 1).reshape(p, -1)
        b = subsequent[event == j].double().transpose(0, 1).reshape(p, -1)
        denom = a.size(1)
        gram = (a @ a.T) / denom
        cross = (b @ a.T) / denom
        scale = gram.diagonal().mean()
        require(finite(gram) and finite(cross) and scale > 0, "no observed action support")
        gram.diagonal().add_(scale * ridge)
        if independent:
            diag = cross.diagonal() / gram.diagonal()
            m = torch.diag(diag.clamp(0.0, 1.0))
            grad = (m @ gram - cross).diagonal()
            gap = ((grad * m.diagonal()).sum() - grad.clamp_max(0.0).sum()).clamp_min(0.0)
        else:
            rate = torch.linalg.eigvalsh(gram)[-1]
            m = _bound(torch.linalg.solve(gram, cross.T).T)
            for _ in range(iterations):
                grad = m @ gram - cross
                candidate = _bound(m - grad / rate)
                if (candidate - m).abs().max() <= 1.0e-11:
                    break
                m = candidate
            grad = m @ gram - cross
            gap = (torch.sum(grad * m) + torch.linalg.svdvals(grad).sum()).clamp_min(0.0)
        value = m.to(storage)
        error = (value.double() @ a - b).norm() / a.norm()
        require(finite(gap) and finite(error), "nonfinite transfer result")
        info.append(
            dict(
                action=j,
                rows=int(counts[j]),
                error_per_input=float(error),
                gap=float(gap),
                ridge_weight=float(scale * ridge),
                rank=int(torch.linalg.matrix_rank(value.double())),
            )
        )
        programs.append(value)
    right = torch.eye(q, dtype=storage, device=previous.device).expand(k, q, q)
    cell = Bounded(torch.stack(programs), right)
    return Fit(cell, dict(shape=[n, p, q], independent=independent, actions=info, estimate=need))
