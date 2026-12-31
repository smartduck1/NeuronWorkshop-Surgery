"""Look for internal predictions before any question reaches the network.

Send only exact prefixes of the same length. The reader callback receives
no suffix, original row number, scoring labels, padding or question type.
Use independent readers, held-out prompts and interventions to test whether
a decodable signal actually affects later answers.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class Capture:
    records: dict
    inverse: torch.Tensor
    lengths: torch.Tensor
    runs: int

    def expand(self, name):
        _require(name in self.records, "unknown prefix measurement")
        return self.records[name][self.inverse].clone()


@torch.no_grad()
def before(ids, ends, read, *, batch=16, max_bytes=512 * 1024**2):
    """Ends are inclusive, measured from the first token, with no left pad.

    Supply CPU long tensors and a callback from a dense [batch, length]
    tensor to {name: finite floating-point matrix}. Duplicate prefixes run
    once. All returned results live on CPU. The bound includes a conservative
    allowance for deduplication and saved measurements, not model internals.
    """
    _require(
        isinstance(ids, torch.Tensor)
        and ids.device.type == "cpu"
        and ids.ndim == 2
        and ids.dtype == torch.long
        and ids.layout == torch.strided
        and min(ids.shape) > 0
        and isinstance(ends, torch.Tensor)
        and ends.device == ids.device
        and ends.dtype == ids.dtype
        and ends.shape == (len(ids),)
        and ends.min() >= 0
        and ends.max() < ids.size(1)
        and type(batch) is int
        and batch > 0
        and type(max_bytes) is int
        and max_bytes > 0
        and callable(read),
        "need aligned CPU indices, a reader and positive budgets",
    )
    ceiling = 96 * ids.numel() + 640 * len(ids)
    _require(ceiling <= max_bytes, "prefix index exceeds budget")
    order = defaultdict(list)
    unique = {}
    ix = []
    for i, k in enumerate(ends.tolist()):
        key = tuple(ids[i, : k + 1].tolist())
        _require(min(key) >= 0, "negative prefix token")
        if key not in unique:
            unique[key] = len(unique)
            order[k + 1].append(key)
        ix.append(unique[key])
    data = {}
    bins = 0
    for n, items in sorted(order.items()):
        for first in range(0, len(items), batch):
            block = items[first : first + batch]
            b = torch.tensor(block, dtype=torch.long)
            indices = torch.tensor([unique[key] for key in block])
            result = read(b)
            _require(
                isinstance(result, dict)
                and result
                and all(type(k) is str and k for k in result)
                and (not data or data.keys() == result.keys()),
                "inconsistent or empty readout",
            )
            for key, t in result.items():
                _require(
                    isinstance(t, torch.Tensor)
                    and t.is_floating_point()
                    and t.ndim == 2
                    and t.size(0) == len(block)
                    and t.size(1) > 0
                    and finite(t),
                    "invalid prefix measurement",
                )
                if key not in data:
                    ceiling += (len(unique) + len(block)) * t.size(1) * t.element_size()
                    _require(ceiling <= max_bytes, "recording exceeds budget")
                    data[key] = torch.empty(len(unique), t.size(1), dtype=t.dtype)
                _require(
                    t.size(1) == data[key].size(1) and t.dtype == data[key].dtype,
                    "readout shape or dtype drift",
                )
                data[key].index_copy_(0, indices, t.detach().cpu())
            bins += 1
    return Capture(data, torch.tensor(ix), torch.tensor([len(z) for z in unique]), bins)


@torch.no_grad()
def bits(batch, name, projection, targets, *, center=None, threshold=0.0):
    """Decode independent binary attributes from a fixed affine projection.

    Includes exact counts on unique prefixes and every queried row. A state
    is complete only when all coordinates have the correct sign. A zero
    response, or one inside the threshold band, is always unresolved.
    """
    import math

    _require(isinstance(batch, Capture) and name in batch.records, "unknown record")
    x = batch.records[name]
    _require(
        isinstance(projection, torch.Tensor)
        and projection.device == x.device
        and projection.is_floating_point()
        and projection.ndim == 2
        and projection.size(0) == x.size(1)
        and finite(projection)
        and isinstance(targets, torch.Tensor)
        and targets.shape == (len(batch.inverse), projection.size(1))
        and targets.dtype in (torch.long, torch.bool)
        and targets.device == x.device
        and ((targets == 0) | (targets == 1)).all()
        and type(threshold) in (float, int)
        and math.isfinite(threshold)
        and threshold >= 0,
        "bad decoder, truth or response threshold",
    )
    if center is not None:
        _require(
            isinstance(center, torch.Tensor)
            and center.device == x.device
            and center.shape == (x.size(1),)
            and center.is_floating_point()
            and finite(center),
            "bad center",
        )
    ix = batch.inverse
    goal = torch.empty((len(x), targets.size(1)), dtype=torch.bool)
    goal[ix] = targets.bool()
    _require(torch.equal(goal[ix], targets.bool()), "identical prefixes have conflicting states")
    a = x.double() if center is None else x.double() - center.double()
    score = a @ projection.double()
    _require(finite(score), "nonfinite decoding")
    active = score.abs() > threshold
    hit = ((score > 0) == goal) & active
    both = hit.all(1)
    report = dict(
        unique=len(goal),
        repeated=len(ix),
        dimensions=goal.size(1),
        active=active.sum(0).tolist(),
        matches=hit.sum(0).tolist(),
        complete=int(both.sum()),
        expanded_complete=int(both[ix].sum()),
        ambiguous=int((~active.all(1)).sum()),
        calls=batch.runs,
    )
    return report, score
