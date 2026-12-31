"""Grade predictions against recorded next tokens without crossing segment boundaries.

These are continuation diagnostics. A different next word may still be a
valid paraphrase. Do not use agreement as an automatic semantic grade.
"""

from __future__ import annotations
import math
import torch
from .graft import _require
from .systems import finite
from .effects import paired


@torch.no_grad()
def targets(ids, *, valid=None, start=None):
    """Return same-shape targets with -1 for invalid or unavailable positions.

    Pass [rows, length] token IDs. valid excludes padding. A true start
    marks the first token of a new document packed inside a row. The
    prediction immediately before such a start is deliberately ignored.
    """
    _require(
        isinstance(ids, torch.Tensor)
        and ids.ndim == 2
        and len(ids) > 0
        and ids.size(1) > 1
        and not ids.is_meta
        and ids.dtype == torch.long
        and ids.min() >= 0,
        "bad token matrix",
    )
    for t in (valid, start):
        _require(
            t is None
            or (
                isinstance(t, torch.Tensor)
                and t.shape == ids.shape
                and t.dtype == torch.bool
                and t.device == ids.device
            ),
            "expected aligned Boolean masks",
        )
    out = ids.new_full(ids.shape, -1)
    out[:, :-1] = ids[:, 1:]
    if start is not None:
        out[:, :-1].masked_fill_(start[:, 1:], -1)
    if valid is not None:
        out[:, :-1].masked_fill_(~(valid[:, 1:] & valid[:, :-1]), -1)
    return out


@torch.no_grad()
def summarize(logits, expected, *, max_bytes=256 * 1024**2):
    """Summarize one batch of flat, unrestricted logits.

    Keep argmax, its lead, surprisal and the rank of the observed token.
    Use chunks in the caller for a large vocabulary. NLL is natural log.
    Ties in target rank are assigned the lowest rank number, and argmax
    uses the usual first-maximum convention.
    """
    _require(
        isinstance(logits, torch.Tensor)
        and logits.ndim == 2
        and min(logits.shape) > 0
        and logits.size(1) > 1
        and logits.is_floating_point()
        and finite(logits)
        and isinstance(expected, torch.Tensor)
        and expected.dtype == torch.long
        and expected.device == logits.device
        and expected.shape == logits.shape[:1]
        and expected.min() >= -1
        and expected.max() < logits.size(1)
        and type(max_bytes) is int
        and max_bytes >= 32 * logits.numel() + 128 * len(logits),
        "invalid logits, labels or budget",
    )
    x = logits.double() if logits.dtype == torch.float64 else logits.float()
    best = x.argmax(1)
    peak = x.topk(2).values
    lead = peak[:, 0] - peak[:, 1]
    selected = x.gather(1, expected.clamp_min(0).view(-1, 1))
    # Shift before reduction to avoid loss of precision at large common offsets.
    z = x - peak[:, :1]
    loss = torch.logsumexp(z, dim=1) + (peak[:, 0] - selected[:, 0])
    _require(finite(lead) and finite(loss), "logit diagnostic overflow")
    rank = (x > selected).sum(1) + 1
    unavailable = expected < 0
    return dict(
        prediction=best,
        lead=lead,
        loss=loss.masked_fill(unavailable, 0.0),
        rank=rank.masked_fill(unavailable, 0),
        truth=expected.clone(),
    )


def _validate(stats):
    _require(
        isinstance(stats, dict)
        and set(stats) == {"prediction", "lead", "loss", "rank", "truth"}
        and all(
            isinstance(t, torch.Tensor) and t.ndim == 2 and t.numel() > 0 and not t.is_meta
            for t in stats.values()
        ),
        "need aligned summary matrices",
    )
    y = stats["truth"]
    known = y >= 0
    _require(
        all(t.shape == y.shape and t.device == y.device for t in stats.values())
        and all(stats[k].dtype == torch.long for k in ("prediction", "truth", "rank"))
        and y.min() >= -1
        and stats["prediction"].min() >= 0
        and (stats["rank"][known] > 0).all()
        and (stats["rank"][~known] == 0).all()
        and (stats["loss"][~known] == 0).all()
        and all(
            stats[k].is_floating_point() and finite(stats[k]) and stats[k].min() >= 0
            for k in ("lead", "loss")
        ),
        "invalid continuation summary",
    )
    return known


def compare(reference, candidate, *, groups=None):
    """Report next-token changes with one independent cluster per sequence by default."""
    a, b = reference, candidate
    valid = _validate(a)
    _validate(b)
    y = a["truth"]
    _require(
        y.device == b["truth"].device and torch.equal(y, b["truth"]) and valid.any(),
        "no shared observations",
    )
    x, z = a["prediction"], b["prediction"]
    was = x == y
    new = z == y
    ix = valid.nonzero()
    rows = ix[:, 0].cpu().tolist()
    _require(groups is None or len(groups) == len(y), "supply one group ID per row")
    clusters = [groups[i] for i in rows] if groups is not None else rows
    impact = paired(was[valid].cpu().numpy(), new[valid].cpu().numpy(), clusters)
    for key in ("gained", "lost"):
        impact[key] = ix[impact[key]].cpu().tolist()

    def stats(r):
        avg = float(r["loss"][valid].double().mean())
        return dict(
            nll=avg,
            bits=avg / math.log(2.0),
            perplexity=math.exp(avg) if avg < 709 else None,
            reciprocal_rank=float(r["rank"][valid].double().reciprocal().mean()),
            ties=int((r["lead"][valid] == 0).sum()),
        )

    return dict(
        positions=y.numel(),
        available=int(valid.sum()),
        changed=int(((x != z) & valid).sum()),
        ignored_changes=int(((x != z) & ~valid).sum()),
        impact=impact,
        lower_loss=int(((b["loss"] < a["loss"]) & valid).sum()),
        higher_loss=int(((b["loss"] > a["loss"]) & valid).sum()),
        reference=stats(a),
        candidate=stats(b),
    )
