"""Follow information at multiple depths without fitting a new model per attribute.

One factor per depth, separate readouts for multiple attributes. The null
comparison deliberately permutes training supervision within declared strata.
These are predictive probes, not evidence of causal use. Follow up with swaps.
"""

from __future__ import annotations
import math
from collections.abc import Mapping
from dataclasses import dataclass
import torch
from .graft import _require
from .systems import RidgeMap, finite


def _states(h):
    return isinstance(h, torch.Tensor) and h.is_floating_point() and h.ndim == 2 and finite(h)


def _labels(y, n, device):
    _require(
        isinstance(y, Mapping)
        and len(y) > 0
        and all(
            type(k) is str
            and k.strip()
            and isinstance(z, torch.Tensor)
            and z.shape == (n,)
            and z.device == device
            and z.dtype == torch.long
            for k, z in y.items()
        ),
        "unaligned attributes",
    )


def _permute(n, strata, seed, device):
    rng = torch.Generator().manual_seed(seed)
    if strata is None:
        return torch.randperm(n, generator=rng, device="cpu").to(device)
    _require(
        isinstance(strata, torch.Tensor) and strata.shape == (n,) and strata.dtype == torch.long,
        "bad strata",
    )
    values, idx = torch.sort(strata.cpu())
    groups = torch.unique_consecutive(values, return_counts=True)[1]
    rows = torch.arange(n)
    for ids in idx.split(groups.tolist()):
        rows[ids] = ids[torch.randperm(len(ids), generator=rng)]
    return rows.to(device)


@dataclass(frozen=True)
class ProbeMap:
    weight: torch.Tensor
    labels: dict
    report: dict

    @torch.no_grad()
    def evaluate(self, features, answers):
        _require(
            _states(features)
            and features.device == self.weight.device
            and features.size(1) == len(self.weight),
            "wrong features",
        )
        _labels(answers, len(features), features.device)
        _require(set(answers) == set(self.labels), "attribute mismatch")
        score = features.to(self.weight) @ self.weight
        _require(finite(score), "overflow")
        summary = {}
        pred = {}
        at = 0
        for name, (values, frequent) in self.labels.items():
            width = len(values)
            actual = answers[name]
            _require(torch.isin(actual, values).all(), "unseen assessment category")
            a, b = score[:, at : at + 2 * width].chunk(2, dim=1)
            at += width * 2
            y = values[a.argmax(1)]
            z = values[b.argmax(1)]
            hit = y == actual
            null = z == actual
            pred[name] = y
            summary[name] = dict(
                rows=len(y),
                correct=int(hit.sum()),
                permuted=int(null.sum()),
                constant=int((actual == frequent).sum()),
                only_signal=int((hit & ~null).sum()),
                only_control=int((null & ~hit).sum()),
            )
        return summary, pred


@torch.no_grad()
def fit(
    features,
    attributes,
    *,
    ridge=0.05,
    seed=102,
    strata=None,
    precision=torch.float64,
    max_classes=128,
    max_bytes=1024**3,
):
    """Train linear ridge probes on aligned, integer-valued attributes.

    The caller supplies disjoint splits. Use split_check on source identities
    (including repeated presentations) before fitting. strata optionally
    preserves group-level confounds in the shuffled-label negative control.
    One permutation is a diagnostic, not a p-value. Tie breaks use sorted
    labels. Budget covers a conservative estimate for tensor workspace.
    """
    _require(
        _states(features)
        and type(seed) is int
        and 0 <= seed < 2**63
        and type(max_classes) is int
        and max_classes >= 2
        and type(max_bytes) is int
        and max_bytes > 0
        and precision in (torch.float32, torch.float64)
        and type(ridge) in (int, float)
        and ridge > 0
        and math.isfinite(ridge),
        "bad settings",
    )
    n, d = features.shape
    _labels(attributes, n, features.device)
    order = _permute(n, strata, seed, features.device)
    _require((order != torch.arange(n, device=order.device)).any(), "permutation is identical")
    meta = {}
    indices = {}
    width = 0
    for k, y in attributes.items():
        values, ix, count = torch.unique(y, sorted=True, return_inverse=True, return_counts=True)
        _require(2 <= len(values) <= max_classes, "attribute must have 2..max_classes values")
        meta[k] = (values.clone(), int(values[count.argmax()]))
        indices[k] = ix
        width += 2 * len(values)
    unit = 4 if precision == torch.float32 else 8
    estimate = unit * (2 * n * d + 3 * min(n, d) ** 2 + width * (4 * n + 3 * d)) + 8 * n * (
        len(attributes) + 6
    )
    _require(estimate <= max_bytes, "probe workspace exceeds budget")
    targets = torch.empty((n, width), device=features.device, dtype=precision)
    at = 0
    for k, (values, _) in meta.items():
        size = len(values)
        active = targets[:, at : at + size]
        active.zero_().scatter_(1, indices[k][:, None], 1.0)
        active.sub_(1.0 / size)
        targets[:, at + size : at + 2 * size] = active[order]
        at += size * 2
    m = RidgeMap(
        features.to(precision), ridge, precision=precision, max_bytes=max_bytes, borrowed=True
    )
    w = m.fit(targets)
    return ProbeMap(
        w,
        meta,
        dict(
            seed=seed,
            estimate=estimate,
            model=m.describe(),
            strata=strata is not None,
            changed={k: int((ix != ix[order]).sum()) for k, ix in indices.items()},
        ),
    )


def split_check(train_ids, test_ids):
    """Identities may repeat within a split. No training identity can recur in evaluation."""
    a = list(train_ids)
    b = list(test_ids)
    _require(
        a
        and b
        and all(
            type(item) in (int, str) and (not isinstance(item, str) or item.strip())
            for item in a + b
        ),
        "expected nonempty source IDs",
    )
    x = set(a)
    y = set(b)
    _require(x.isdisjoint(y), "overlapping sources")
    return dict(train=len(x), test=len(y), train_views=len(a), test_views=len(b))
