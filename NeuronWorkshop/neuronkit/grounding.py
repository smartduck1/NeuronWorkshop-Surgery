"""Measure whether a text prediction retrieves actual stimuli in a fixed sensory geometry."""

import torch
from .envelope import _matrix
from .graft import _require


@torch.no_grad()
def rank_views(state, axes, views):
    """state [examples,rank], axes [rank,features], views [examples,candidates,features].
    Ranks within each group by the inner product with the predicted sensory contrast.
    Every example needs two or more alternatives. Candidate order is arbitrary.
    """
    _require(
        _matrix(state) and _matrix(axes) and state.size(1) == axes.size(0),
        "bad contrast geometry",
    )
    _require(
        views.ndim == 3
        and views.is_floating_point()
        and views.shape[0] == len(state)
        and views.size(1) > 1
        and views.size(2) == axes.size(1)
        and torch.isfinite(views).all()
        and views.device == state.device == axes.device,
        "bad candidate set",
    )
    z = views.float()
    s = torch.einsum(
        "ef,ecf->ec", state.float() @ axes.float(), z - z.mean(1, keepdim=True)
    )
    _require(torch.isfinite(s).all(), "nonfinite contrasts")
    best = s.argmax(1)
    ties = (s == s.amax(1, keepdim=True)).sum(1) > 1
    return best.masked_fill(ties, -1), s


@torch.no_grad()
def embed_views(features, axes, center):
    """Project one photograph at a time with a fixed training center. No paired test centering."""
    _require(
        _matrix(features)
        and _matrix(axes)
        and features.size(1) == axes.size(1)
        and center.shape == (features.size(1),)
        and torch.isfinite(center).all()
        and center.is_floating_point()
        and center.device == axes.device == features.device,
        "invalid sensory geometry",
    )
    A = axes.double()
    _require(int(torch.linalg.matrix_rank(A)) == len(A), "rank deficient axes")
    z = ((features.double() - center.double()) @ torch.linalg.pinv(A)).float()
    _require(torch.isfinite(z).all(), "nonfinite embedding")
    return z
