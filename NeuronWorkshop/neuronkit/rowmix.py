"""Combine independent gate rows under common negative controls. Keep the old row as fallback."""

import torch, math
from .graft import _require
from .envelope import _matrix


@torch.no_grad()
def row_mix(
    fallback,
    candidates,
    quiet,
    signals,
    targets,
    *,
    ceiling=-16.0,
    opening=9.0,
    steps=10,
):
    """Maximize the number of signals reaching opening in ALL views, per row.
    Signals have shape (views, cases, width). A target is the row responsible for that case.
    Only a proxy for accuracy. The entire network must be checked after combining rows.
    """
    _require(
        _matrix(fallback)
        and _matrix(quiet)
        and quiet.device == fallback.device
        and quiet.size(1) == fallback.size(1),
        "invalid quiet controls",
    )
    _require(
        type(steps) is int
        and 1 <= steps <= 1000
        and math.isfinite(ceiling)
        and math.isfinite(opening)
        and ceiling < 0 < opening,
        "invalid thresholds",
    )
    _require(
        len(candidates) > 0
        and all(
            _matrix(x)
            and x.shape == fallback.shape
            and x.device == fallback.device
            and x.dtype == fallback.dtype
            for x in candidates
        ),
        "unaligned candidates",
    )
    _require(
        signals.ndim == 3
        and min(signals.shape) > 0
        and signals.size(2) == fallback.size(1)
        and signals.device == fallback.device
        and signals.is_floating_point()
        and torch.isfinite(signals).all(),
        "bad signal views",
    )
    _require(
        targets.device == fallback.device
        and targets.dtype == torch.long
        and targets.shape == (signals.size(1),)
        and targets.min() >= 0
        and targets.max() < len(fallback),
        "bad class labels",
    )
    options = [(-1, 0.0)] + [
        (i, k / steps) for i in range(len(candidates)) for k in range(1, steps + 1)
    ]
    fitted = []
    details = []
    for row, start in enumerate(fallback):
        choices = torch.stack(
            [
                start.float()
                if i < 0
                else torch.lerp(start.float(), candidates[i][row].float(), t)
                for i, t in options
            ]
        ).to(fallback)
        w = choices.float().T.contiguous()
        peak = (quiet.float() @ w).amax(0)
        active = (signals[:, targets == row].float() @ w).amin(0)
        _require(
            torch.isfinite(peak).all()
            and torch.isfinite(active).all()
            and peak[0] <= ceiling,
            "unsafe fallback or nonfinite data",
        )
        score = (active >= opening).sum(0)
        score[peak > ceiling] = -1
        # Stable ties prefer the original row and then the first candidate at its smallest useful gain.
        selected = int(score.argmax())
        fitted.append(choices[selected])
        details.append(
            dict(
                row=row,
                candidate=options[selected][0],
                fraction=options[selected][1],
                peak=float(peak[selected]),
                coverage=int(score[selected]),
                previous=int(score[0]),
            )
        )
    return torch.stack(fitted), details
