"""Measure whether an observed prefix depends on the future or on row placement."""

from __future__ import annotations
import torch
from .graft import _require
from .systems import finite


@torch.no_grad()
def audit_prefix(ids, stop, run, *, fill, repeat=2):
    """Paired rows share the same prefix through inclusive index stop.

    run(ids) returns an ordered dict of [batch, ...] observations made on
    prefix positions only. It must rebuild all masks or other inputs and
    return independent, deterministic measurements. This is a finite test,
    not proof of causality. Tolerance is intentionally zero.
    """
    _require(
        isinstance(ids, torch.Tensor)
        and ids.ndim == 2
        and ids.dtype == torch.long
        and min(ids.shape) > 0
        and len(ids) % 2 == 0
        and type(fill) is int
        and fill >= 0
        and type(repeat) is int
        and repeat >= 2,
        "supply pairs of token rows, a fill ID and at least two runs",
    )
    _require(
        isinstance(stop, torch.Tensor)
        and stop.dtype == torch.long
        and stop.device == ids.device
        and stop.shape == (len(ids),)
        and stop.min() >= 0
        and stop.max() < ids.size(1) - 1,
        "bad or missing prefix stops",
    )
    perm = torch.arange(len(ids), device=ids.device) ^ 1
    after = torch.arange(ids.size(1), device=ids.device)[None, :] > stop[:, None]
    _require(
        torch.equal(stop, stop[perm])
        and (ids[~after] == ids[perm][~after]).all()
        and (ids != ids[perm]).any(1).all(),
        "paired rows must differ only after the stop",
    )

    def measure(x):
        raw = run(x.clone())
        _require(
            isinstance(raw, dict)
            and raw
            and all(
                isinstance(k, str)
                and k
                and isinstance(a, torch.Tensor)
                and a.ndim >= 1
                and len(a) == len(ids)
                and a.is_floating_point()
                and finite(a)
                for k, a in raw.items()
            ),
            "need named finite observations with one row per example",
        )
        return {k: a.detach().clone() for k, a in raw.items()}

    ref = measure(ids)
    tags = ("repeat", "swap", "blank", "position")
    table = {k: {} for k in ref}
    first = {t: None for t in tags}

    def compare(mode, other):
        _require(list(other) == list(ref), "trace layout changed")
        for k, v in ref.items():
            z = other[k]
            _require(
                z.shape == v.shape and v.dtype == z.dtype and v.device == z.device,
                "trace shape changed",
            )
            delta = (v.double() - z.double()).abs().reshape(len(ids), -1)
            _require(finite(delta), "observation difference overflow")
            score = dict(moved=int((delta > 0).any(1).sum()), maximum=float(delta.max()))
            if score["moved"] and first[mode] is None:
                first[mode] = k
            old = table[k].get(mode, {})
            table[k][mode] = {a: max(i, old.get(a, 0)) for a, i in score.items()}

    for _ in range(repeat - 1):
        compare("repeat", measure(ids))
    compare("swap", measure(ids[perm]))
    blank = measure(ids.masked_fill(after, fill))
    compare("blank", blank)
    # The two inputs in each pair are identical here.
    previous = ref
    ref = blank
    compare("position", {k: v[perm.to(v.device)] for k, v in blank.items()})
    ref = previous
    status = (
        "unstable"
        if first["repeat"] is not None
        else "suffix_sensitive"
        if first["swap"] is not None or first["blank"] is not None
        else "row_sensitive"
        if first["position"] is not None
        else "matched"
    )
    return dict(
        status=status, first=first, fields=table, rows=len(ids), sequence=ids.size(1), repeat=repeat
    )
