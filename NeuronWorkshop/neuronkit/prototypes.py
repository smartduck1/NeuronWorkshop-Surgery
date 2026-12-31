"""Compile a group of neural detectors and measure every supplied quiet row.

A useful source for connecting exact computing primitives to a continuous
host. Each neuron takes an inner product with a normalized prototype.
Pool multiple prototypes into one feature only after the clipping stage.
Specify trusted row IDs only at design time. Forward receives vectors.
"""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .object_store import require
from .systems import finite


def _constant(t):
    return isinstance(t, torch.Tensor) and t.dtype == torch.float32 and finite(t)


class Bank(nn.Module):
    def __init__(self, directions, bounds, mixing):
        super().__init__()
        require(
            all(
                _constant(t) and t.ndim == 2 and t.device == directions.device
                for t in (directions, bounds, mixing)
            )
            and bounds.shape == (len(directions), 2)
            and mixing.size(1) == len(directions)
            and (bounds[:, 1] > bounds[:, 0]).all()
            and (bounds[:, 0] > 0).all()
            and (directions.norm(dim=1) > 0).all()
            and ((mixing == 0) | (mixing == 1)).all()
            and (mixing.sum(0) == 1).all()
            and (mixing.sum(1) > 0).all(),
            "bad prototypes, routing or separation",
        )
        for k, v in dict(directions=directions, bounds=bounds, mixing=mixing).items():
            self.register_buffer(k, v.detach().contiguous().clone())
        self.eval()

    def forward(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.numel()
            and x.is_floating_point()
            and x.size(-1) == self.directions.size(1)
            and x.device == self.directions.device
            and self.directions.dtype == torch.float32,
            "expected vectors and a float32 detector",
        )
        with torch.autocast(x.device.type, enabled=False):
            lo, hi = self.bounds.unbind(-1)
            raw = F.linear(F.normalize(x.float(), dim=-1, eps=1.0e-10), self.directions)
            return F.linear(((raw - lo) / (hi - lo)).clamp(0.0, 1.0), self.mixing).clamp(0.0, 1.0)

    def payload(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    @classmethod
    def restore(cls, values):
        require(
            isinstance(values, dict) and set(values) == {"directions", "bounds", "mixing"},
            "bad detector file",
        )
        return cls(**values)


@torch.no_grad()
def compile_bank(
    population, groups, *, chunk=2048, guard=0.25, minimum=0.025, max_bytes=256 * 1024**2
):
    """Partition some of [rows,width] into features. Other rows must stay silent.

    The caller keeps the population unmodified for both passes. max_bytes
    limits estimated extra workspace, excluding the borrowed population.
    Diagnostics are empirical on these activations only. Test on the real
    host after conversion, including all non-text inputs.
    """
    require(
        isinstance(population, torch.Tensor)
        and population.ndim == 2
        and min(population.shape) > 0
        and population.is_floating_point()
        and not population.is_meta
        and population.layout == torch.strided
        and type(chunk) is int
        and chunk >= 1
        and type(max_bytes) is int
        and max_bytes > 0
        and type(guard) in (float, int)
        and 0 < guard < 0.5
        and type(minimum) in (float, int)
        and 0 < minimum < 1
        and type(groups) in (list, tuple)
        and len(groups)
        and all(type(q) in (list, tuple) and q for q in groups),
        "invalid population, grouping or limits",
    )
    n, d = population.shape
    keys = [v for q in groups for v in q]
    r = len(keys)
    k = len(groups)
    h = min(chunk, n)
    require(
        all(type(i) is int and 0 <= i < n for i in keys) and len(set(keys)) == r < n,
        "need distinct in-range prototype rows and a quiet population",
    )
    require(
        max_bytes >= 4 * (r * d * 6 + h * (5 * d + 8 * r) + 6 * r * k + 16 * r + 3 * n),
        "detector over budget",
    )
    dev = population.device
    with torch.autocast(dev.type, enabled=False):
        ix = torch.tensor(keys, device=dev)
        tag = torch.tensor([j for j, g in enumerate(groups) for _ in g], device=dev)
        names = torch.full((n,), k, device=dev, dtype=torch.long)
        names[ix] = tag
        centers = population.index_select(0, ix).float()
        basis = F.normalize(centers, dim=1)
        require(finite(basis) and (basis.norm(dim=1) >= 0.9999).all(), "degenerate prototypes")
        mixing = F.one_hot(tag, num_classes=k).T.float()
        high = basis.new_full((r,), -2.0)
        own = (basis * basis).sum(1)
        for start in range(0, n, h):
            x = population[start : start + h].float()
            require(finite(x), "non-finite population")
            z = F.linear(F.normalize(x, dim=1, eps=1.0e-10), basis)
            z.masked_fill_(names[start : start + h, None] == tag[None, :], -2.0)
            high = torch.maximum(high, z.amax(0))
        gap = own - high
        require((gap >= minimum).all(), "a quiet row is too close to a prototype")
        low = high.clamp_min(0) + guard * (own - high.clamp_min(0))
        top = own - guard * (own - high.clamp_min(0))
        bank = Bank(basis, torch.stack((low, top), 1), mixing)
        for start in range(0, n, h):
            v = bank(population[start : start + h])
            expect = F.one_hot(names[start : start + h], num_classes=k + 1)[:, :k]
            require((expect == v).all(), "imprecise detector response")
        return bank, dict(
            rows=n,
            live=r,
            groups=k,
            dark=n - r,
            minimum_gap=float(gap.min()),
            max_off=float(high.max()),
            minimum_on=float(own.min()),
            guard=guard,
        )
