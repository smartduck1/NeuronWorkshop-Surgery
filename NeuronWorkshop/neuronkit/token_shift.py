"""Count hidden losses, gains and wrong-to-wrong swaps in paired token panels.

Unchanged totals can conceal new errors and a systematic bias toward one
token. Unknown targets are reported separately. An observed next token
is a diagnostic reference, not the only meaningful continuation.
"""

from collections import Counter
import torch
from .graft import _require


def audit(reference, candidate, truth, *, limit=20):
    """Inputs are matching 1D or 2D long tensors. Use -1 only for unscored truth."""
    _require(
        type(limit) is int
        and limit > 0
        and all(
            isinstance(x, torch.Tensor)
            and x.ndim in (1, 2)
            and x.numel() > 0
            and x.dtype == torch.long
            and x.layout == torch.strided
            and not x.is_meta
            and x.shape == reference.shape
            and x.device == reference.device
            for x in (reference, candidate, truth)
        )
        and reference.min() >= 0
        and candidate.min() >= 0
        and truth.min() >= -1,
        "malformed token panel",
    )
    valid = truth >= 0
    _require(valid.any(), "missing reference observations")
    old = reference == truth
    new = candidate == truth
    changed = (reference != candidate) & valid
    lost = old & ~new
    gained = new & ~old
    left = Counter(reference[valid].tolist())
    right = Counter(candidate[valid].tolist())
    target = Counter(truth[valid].tolist())
    keep = Counter(reference[old].tolist())
    matches = Counter(candidate[new].tolist())
    incoming = Counter(candidate[lost].tolist())
    outgoing = Counter(reference[gained].tolist())
    vocab = sorted(set(left) | set(right))
    switches = Counter(zip(reference[changed].tolist(), candidate[changed].tolist()))

    def detail(k):
        return dict(
            token=k,
            before=left[k],
            after=right[k],
            change=right[k] - left[k],
            observed=target[k],
            matches_before=keep[k],
            matches_after=matches[k],
            displaced_correct=incoming[k],
            corrected_away=outgoing[k],
        )

    order = sorted(vocab, key=lambda k: (-abs(right[k] - left[k]), -incoming[k], k))
    return dict(
        available=int(valid.sum()),
        unscored=int((~valid).sum()),
        unscored_changes=int(((reference != candidate) & ~valid).sum()),
        correct_before=int(old.sum()),
        correct_after=int(new.sum()),
        changed=int(changed.sum()),
        gained=int(gained.sum()),
        lost=int(lost.sum()),
        still_wrong_changed=int((changed & ~(old | new)).sum()),
        gained_at=gained.nonzero().tolist(),
        lost_at=lost.nonzero().tolist(),
        histogram_distance=sum(abs(right[k] - left[k]) for k in vocab) / (2 * int(valid.sum())),
        largest=[detail(k) for k in order[:limit] if right[k] != left[k]],
        displacements=[
            detail(k) for k in sorted(incoming, key=lambda k: (-incoming[k], k))[:limit]
        ],
        frequent=[dict(before=i, after=j, count=n) for (i, j), n in switches.most_common(limit)],
    )
