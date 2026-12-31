"""Intervene on a particular visit of a reused, bias-free or biased linear projection."""

from contextlib import contextmanager
from dataclasses import dataclass
import torch
from .graft import _require


@dataclass(frozen=True)
class Edge:
    projection: torch.nn.Linear
    first: int
    factors: torch.Tensor
    axes: torch.Tensor
    gain: float = 1.0

    def validate(self):
        m = self.projection
        _require(
            isinstance(m, torch.nn.Linear) and not m.training,
            "use an eval-mode linear layer",
        )
        _require(
            type(self.first) is int and 0 <= self.first < m.in_features,
            "invalid column offset",
        )
        f, b = self.factors, self.axes
        _require(
            f.ndim == b.ndim == 2
            and f.size(0) == m.in_features - self.first
            and f.size(1) == b.size(0) > 0
            and b.size(1) == m.out_features,
            "factor dimensions",
        )
        _require(
            f.device == b.device == m.weight.device
            and f.dtype == b.dtype == torch.float32
            and torch.isfinite(f).all()
            and torch.isfinite(b).all(),
            "bad factors",
        )
        # Check the actual folded matrix, including its storage precision.
        reconstructed = ((b.T @ f.T) * self.gain).to(m.weight.dtype)
        _require(
            torch.isfinite(reconstructed).all()
            and torch.equal(reconstructed, m.weight[:, self.first :]),
            "factors do not match installed columns",
        )


@contextmanager
def intervene(edges, visits, *, targets=(), columns=None, action="observe"):
    """Wrap ONE forward pass. Batch members 0/1, 2/3, ... must be paired for swaps.
    keys are (layer, zero-based visit). Records are taken BEFORE each intervention.
    """
    _require(type(visits) is int and visits > 0 and edges, "missing visits or edges")
    _require(action in ("observe", "cut", "swap"), "unknown intervention")
    _require(
        len({id(e.projection) for e in edges.values()}) == len(edges), "duplicate site"
    )
    targets = set(targets)
    _require(bool(targets) == (action != "observe"), "action/target mismatch")
    _require(
        all(i in edges and type(j) is int and 0 <= j < visits for i, j in targets),
        "bad intervention site",
    )
    positions = None if columns is None else tuple(columns)
    if positions is not None:
        _require(
            targets
            and len(positions) > 0
            and len(set(positions)) == len(positions)
            and all(
                type(k) is int and 0 <= k < edges[i].axes.size(0)
                for i, j in targets
                for k in positions
            ),
            "bad subspace",
        )
    log = {}
    counts = {i: 0 for i in edges}
    handles = []

    def hook(i, e):
        def step(layer, inputs, out):
            _require(
                not torch.is_grad_enabled(), "diagnostic use requires torch.no_grad"
            )
            key = (i, counts[i])
            counts[i] += 1
            x = inputs[0][..., e.first :].float()
            _require(x.ndim >= 2 and len(x) > 0, "batch dimension required")
            code = x @ e.factors
            _require(torch.isfinite(code).all(), "nonfinite activity")
            log[key] = code.detach().cpu()
            if key not in targets:
                return
            if positions is None:
                contribution = torch.nn.functional.linear(
                    x, layer.weight[:, e.first :].float()
                )
            else:
                contribution = (
                    code[..., list(positions)] @ e.axes[list(positions)]
                ) * e.gain
            delta = -contribution
            if action == "swap":
                _require(len(x) % 2 == 0, "pair every input")
                delta = delta + contribution[torch.arange(len(x), device=x.device) ^ 1]
            return (out.float() + delta).to(out)

        return step

    try:
        for i, e in edges.items():
            e.validate()
            handles.append(e.projection.register_forward_hook(hook(i, e)))
        yield log
        _require(all(n == visits for n in counts.values()), "unexpected visit count")
    finally:
        for h in handles:
            h.remove()


def paired_changes(before, after, truth):
    _require(
        before.shape == after.shape == truth.shape
        and truth.ndim == 1
        and truth.numel() > 0,
        "aligned one-dimensional predictions required",
    )
    a = before.eq(truth)
    b = after.eq(truth)
    return dict(
        n=len(a),
        before=int(a.sum()),
        after=int(b.sum()),
        changed=int((before != after).sum()),
        wins=torch.where(b & ~a)[0].tolist(),
        losses=torch.where(a & ~b)[0].tolist(),
    )
