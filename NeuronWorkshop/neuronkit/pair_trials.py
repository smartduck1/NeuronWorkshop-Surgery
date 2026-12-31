"""Counterfactual tests of two-source selection with paired requests.

For each board evaluate both requests in the native order, then again
with only the locations of the two items exchanged. Each request must
then have the other request's original target. Keep all four observations
in one inference cluster. An unchanged wrong answer cannot earn credit.
"""

from __future__ import annotations
import torch
from .effects import paired
from .graft import _require


def swap_inputs(x, left, right):
    """Swap equal-width slots of a tensor. Do not touch the request."""
    _require(
        isinstance(x, torch.Tensor)
        and x.ndim >= 2
        and x.numel()
        and not x.is_meta
        and x.layout == torch.strided
        and all(
            type(t) is tuple
            and len(t) == 2
            and all(type(n) is int for n in t)
            and 0 <= t[0] < t[1] <= x.size(-1)
            for t in (left, right)
        )
        and left[1] - left[0] == right[1] - right[0]
        and (left[1] <= right[0] or right[1] <= left[0]),
        "invalid item slots",
    )
    y = x.detach().clone()
    a = slice(*left)
    b = slice(*right)
    y[..., a] = x[..., b]
    y[..., b] = x[..., a]
    return y


def _validate(*arrays):
    x = arrays[0]
    _require(
        all(
            isinstance(t, torch.Tensor)
            and t.dtype == torch.long
            and t.ndim == 3
            and min(t.shape) > 0
            and t.size(1) >= 2
            and t.size(2) == 2
            and not t.is_meta
            and t.shape == x.shape
            and t.device == x.device
            and t.min() >= 0
            for t in arrays
        ),
        "need observed nonnegative words [modes, boards, two requests]",
    )
    _require((x[:, :, 0] != x[:, :, 1]).all(), "ambiguous target pair")


def _score(y, a, b):
    correct = a == y
    moved = b == y.flip(-1)
    strict = correct.all(-1) & moved.all(-1)
    return dict(
        direct=correct.flatten(1),
        exchanged=moved.flatten(1),
        original_pair=correct.all(-1),
        reversed_pair=moved.all(-1),
        all_four=strict,
        changed=(a != b).flatten(1),
        unchanged_wrong=((a == b) & ~correct).flatten(1),
        follows_exchange=(a == b.flip(-1)).all(-1),
        broken_by_exchange=correct.all(-1) & ~moved.all(-1),
    )


def compare(
    truth, reference, proposal, swapped_reference, swapped_proposal, *, modes, clusters=None
):
    """Grade explicit observations, with a paired interval over whole boards.

    truth and all predictions must have shape [modes, boards, 2] with
    the original order of requests retained after swapping the items.
    Modes need not be independent. The joint endpoint requires all modes.
    Report each mode and the joint endpoint. Never pool views as new boards.
    """
    _validate(truth, reference, proposal, swapped_reference, swapped_proposal)
    r, n, _ = truth.shape
    _require(
        isinstance(modes, (tuple, list))
        and len(modes) == r
        and all(type(x) is str and x and x != "joint" for x in modes)
        and len(set(modes)) == r,
        "mode labels changed",
    )
    if clusters is None:
        clusters = list(range(n))
    a, b = [
        _score(truth, x, y)
        for x, y in ((reference, swapped_reference), (proposal, swapped_proposal))
    ]

    def effect(x, y):
        return paired(x.cpu().numpy(), y.cpu().numpy(), clusters)

    data = {}
    for i, mode in enumerate(modes):
        row = {}
        for k in a:
            old = a[k][i]
            new = b[k][i]
            row[k] = dict(
                total=old.numel(),
                before=int(old.sum()),
                after=int(new.sum()),
                more=int((~old & new).sum()),
                fewer=int((old & ~new).sum()),
            )
        row["boards"] = effect(a["original_pair"][i], b["original_pair"][i])
        row["strict"] = effect(a["all_four"][i], b["all_four"][i])
        data[mode] = row
    strict = effect(a["all_four"].all(0), b["all_four"].all(0))
    both = effect(a["original_pair"].all(0), b["original_pair"].all(0))
    data["joint"] = dict(boards=both, strict=strict)
    return data


def cross_recordings(native, other, *, modes, voice_free):
    """Compare two recordings per request using the same picture board.

    Do not count a repeated voice-free prediction as new evaluation data.
    A discrepancy on a voice-free control flags order or numerical drift.
    """
    _require(
        isinstance(native, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and native.shape == other.shape
        and native.device == other.device
        and native.dtype == torch.long
        and other.dtype == torch.long
        and native.ndim == 3
        and native.size(-1) == 2
        and native.numel() > 0
        and native.min() >= 0
        and other.min() >= 0
        and len(modes) == len(native)
        and len(set(modes)) == len(modes)
        and set(voice_free) <= set(modes),
        "unmatched recordings",
    )
    return {
        k: dict(
            controls=k in voice_free,
            requests=int(x.numel()),
            different=int((x != y).sum()),
            boards_changed=int((x != y).any(1).sum()),
        )
        for k, x, y in zip(modes, native, other, strict=True)
    }
