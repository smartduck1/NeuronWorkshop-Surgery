"""Withhold entire operations, including their repetitions across nouns and templates."""

import torch
from .graft import _require


def operation_folds(train, probe):
    """Inputs are rows of integer condition IDs. Both panels must cover the same operations."""
    _require(
        all(
            isinstance(t, torch.Tensor)
            and t.ndim == 2
            and t.numel() > 0
            and t.dtype == torch.long
            for t in (train, probe)
        )
        and train.size(1) == probe.size(1)
        and train.device == probe.device,
        "expected aligned integer condition matrices",
    )
    keys = torch.unique(train, dim=0)
    _require(
        len(keys) >= 2 and torch.equal(keys, torch.unique(probe, dim=0)),
        "different operation coverage",
    )
    for key in keys:
        keep = (train != key).any(1)
        test = (probe == key).all(1)
        yield tuple(key.tolist()), keep.nonzero().flatten(), test.nonzero().flatten()
