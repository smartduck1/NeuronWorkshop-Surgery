"""Preview ordinary affine-head edits and sparse single-rival veto edits with no parameter writes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from crossbook import advice
from scipy.optimize import linprog


def finite(*xs):
    if not all(x.is_floating_point() and bool(torch.isfinite(x).all()) for x in xs):
        raise ValueError("Expected finite floating point tensors")


@torch.no_grad()
def affine_preview(inputs, logits, edits, biases=None):
    """Exact affine delta for frozen activations. Supply [edits,outputs,inputs] and optional [edits,outputs]."""
    finite(inputs, logits, edits)
    if (
        inputs.ndim != 2
        or logits.ndim != 2
        or logits.shape[0] != len(inputs)
        or edits.ndim != 3
        or edits.shape[1:] != (logits.shape[1], inputs.shape[1])
    ):
        raise ValueError("Incompatible shapes")
    change = inputs @ edits.transpose(1, 2)
    if biases is not None:
        finite(biases)
        if biases.shape != edits.shape[:2]:
            raise ValueError("Invalid bias shape")
        change = change + biases[:, None, :]
    forecast = logits + change
    finite(forecast)
    return forecast


@dataclass
class Slice:
    h: torch.Tensor
    b: torch.Tensor
    z: torch.Tensor
    left: torch.Tensor
    rival: torch.Tensor
    gap: torch.Tensor
    proposed: torch.Tensor
    initial: torch.Tensor

    @classmethod
    @torch.no_grad()
    def capture(cls, head, h, b, z):
        finite(h, b, z, head.weight, head.bias)
        if (
            b.ndim != 2
            or z.shape != b.shape
            or h.shape != (len(b), head.in_features)
            or b.size(1) != head.out_features
        ):
            raise ValueError("Invalid capture")
        if (h < 0).any():
            raise ValueError("Monotone editing requires nonnegative activations")
        left = b.argmax(1)
        rival = z.argmax(1)
        inc = advice(z)
        if ((inc > 0).sum(1) > 1).any():
            raise ValueError("Only one active proposal is supported")
        ids = torch.arange(len(h))
        gap = b[ids, left] - b[ids, rival]
        return cls(h, b, z, left, rival, gap, inc[ids, rival], head(h)[ids, rival])

    def forecast(self, shift=None):
        v = self.initial if shift is None else self.initial + shift
        if v.shape != self.initial.shape:
            raise ValueError("Wrong shift shape")
        finite(v)
        reduction = torch.relu(self.proposed - torch.relu(v))
        ids = torch.arange(len(v))
        a = self.b[ids, self.left]
        b = self.b[ids, self.rival] + reduction
        return torch.where(
            (b > a) | ((a == b) & (self.rival < self.left)), self.rival, self.left
        )

    def project(self, delta):
        """Score only affected rows. No weight changes or base model forward calls."""
        finite(delta)
        if delta.shape != (self.b.size(1), self.h.size(1)):
            raise ValueError("Invalid edit dimensions")
        return (self.h * delta[self.rival]).sum(1)

    @property
    def boundary(self):
        return self.proposed - self.gap - self.initial


def score(p, y, out):
    a = p.left == y
    old = p.forecast() == y
    new = out == y
    return {
        k: int(v.sum())
        for k, v in {
            "old_wins": ~a & old,
            "old_losses": a & ~old,
            "kept": ~a & old & new,
            "fixed": a & ~old & new,
            "wins": ~a & new,
            "losses": a & ~new,
            "dropped": old & ~new,
            "changed": p.forecast() != out,
            "missed": (old | a) & ~new,
        }.items()
    }


@torch.no_grad()
def sparse_repair(p, y, limit=0.04):
    """Minimize total added veto weight. Respect every earlier gain and repair every traced loss."""
    import numpy as np

    if y.ndim != 1 or y.shape != p.left.shape or limit <= 0:
        raise ValueError("Invalid constraints")
    base = p.left == y
    current = p.forecast() == y
    harm = base & ~current
    preserve = ~base & current
    delta = p.h.new_zeros((p.b.size(1), p.h.size(1)))
    naive = torch.zeros_like(delta)
    log = []
    for k in torch.unique(p.rival[harm]).tolist():
        bad = harm & (p.rival == k)
        safe = preserve & (p.rival == k)
        columns = (p.h[bad] > 1e-8).any(0)
        if not columns.any():
            raise ValueError("No editable activation for requested correction")
        constraint = torch.cat((-p.h[bad][:, columns], p.h[safe][:, columns]))
        rhs = torch.cat(
            (-p.boundary[bad] - limit, (p.boundary[safe] * 0.8).clamp_min(0))
        )
        # Compare maximum-activation edits with a joint sparse edit. Both only increase inhibition.
        for i in bad.nonzero().flatten():
            j = int(p.h[i].argmax())
            naive[k, j] = max(
                float(naive[k, j]), float((p.boundary[i] + limit) / p.h[i, j])
            )
        sol = linprog(
            np.ones(int(columns.sum())),
            A_ub=constraint.double().numpy(),
            b_ub=rhs.double().numpy(),
            bounds=(0, None),
            method="highs",
        )
        if not sol.success:
            raise ValueError(f"No safe nonnegative edit for channel {k}: {sol.message}")
        delta[k, columns] = torch.from_numpy(sol.x).to(delta)
        log.append(
            {
                "channel": k,
                "losses": int(bad.sum()),
                "protected": int(safe.sum()),
                "active": int(delta[k].count_nonzero()),
                "l1": float(delta[k].sum()),
            }
        )
    check = score(p, y, p.forecast(p.project(delta)))
    if check["missed"]:
        raise ValueError("Potential regression. Reject the proposed edit.")
    return delta, naive, log


def packed(delta):
    return [[k, j, float(delta[k, j])] for k, j in delta.nonzero().tolist()]


def unpacked(shape, entries):
    out = torch.zeros(shape)
    for k, j, v in entries:
        if not (0 <= k < shape[0] and 0 <= j < shape[1]) or out[k, j] != 0:
            raise ValueError("Malformed coordinate")
        out[k, j] = v
    finite(out)
    return out


def sparse_sweep(p, edits):
    """Return a vector of exact choices per proposed patch, without allocating E×N×V logits."""
    unique = sorted({(k, j) for patch in edits for k, j, _ in patch})
    if not unique:
        return p.forecast().repeat(len(edits), 1)
    table = {pair: i for i, pair in enumerate(unique)}
    d = p.h.new_zeros((len(edits), len(unique)))
    for e, patch in enumerate(edits):
        for k, j, v in patch:
            if not 0 <= k < p.b.size(1) or not 0 <= j < p.h.size(1):
                raise ValueError("Bad edit coordinate")
            d[e, table[k, j]] += v
    finite(d)
    idx = torch.tensor(unique, device=p.h.device)
    impacts = (p.rival[:, None] == idx[:, 0]) * p.h[:, idx[:, 1]]
    return torch.stack([p.forecast(t) for t in d @ impacts.T])
