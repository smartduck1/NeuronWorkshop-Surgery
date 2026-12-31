"""Use the actual batch boundaries from stored activations for every replay.

Use one unique ID for each evaluated row. IDs are zero-based indices in
canonical storage. Require a complete permutation before scoring any trial.
The replay order and the captured positions must come from the same run.
Matching sizes cannot prove it. Bind that identity to the cut context.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require


@dataclass(frozen=True)
class Layout:
    order: torch.Tensor
    sizes: tuple
    restore: torch.Tensor
    stamp: tuple

    def parts(self):
        require(
            self.stamp == (self.order._version, self.restore._version), "replay indices changed"
        )
        return self.order.split(self.sizes)

    def merge(self, outputs):
        require(
            isinstance(outputs, (list, tuple))
            and len(outputs) == len(self.sizes)
            and all(
                isinstance(q, torch.Tensor)
                and q.ndim
                and len(q) == n
                and q.shape[1:] == outputs[0].shape[1:]
                and q.dtype == outputs[0].dtype
                and q.device == outputs[0].device
                and q.layout == torch.strided
                and not q.is_meta
                for q, n in zip(outputs, self.sizes)
            ),
            "unaligned or incompatible outputs",
        )
        self.parts()
        return torch.cat(outputs, dim=0).index_select(0, self.restore.to(outputs[0].device))


def align(order, visits, *, get=None, max_bytes=128 * 1024**2):
    """Inspect the saved leading dimension for each visit in execution order."""
    require(
        isinstance(order, torch.Tensor)
        and order.dtype == torch.long
        and order.ndim == 1
        and order.device.type == "cpu"
        and order.layout == torch.strided
        and len(order) > 0
        and type(max_bytes) is int
        and max_bytes >= 112 * len(order)
        and isinstance(visits, (list, tuple))
        and 0 < len(visits) <= len(order)
        and (get is None or callable(get)),
        "invalid or excessive row order",
    )
    if get is None:
        get = lambda view: getattr(view, "state", None)
    sizes = []
    for part in visits:
        value = get(part)
        require(
            isinstance(value, torch.Tensor) and value.ndim > 0 and len(value) > 0,
            "missing batch axis",
        )
        sizes.append(len(value))
    with torch.inference_mode(False):
        ids = order.clone().contiguous()
        sorted_ids, restore = ids.sort()
        require(
            sum(sizes) == len(ids) and torch.equal(sorted_ids, torch.arange(len(ids))),
            "missing, duplicated or extra cases",
        )
        return Layout(ids, tuple(sizes), restore, (ids._version, restore._version))
