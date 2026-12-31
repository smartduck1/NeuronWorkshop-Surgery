"""Change attention to entire spans at once, without replaying their keys.

A group can be a phrase, part of a picture, or a time range. Give every
visible key one group. For each trial, all members of a group share the
same logit offset. This preserves relative weights inside each group.
Collapse positions into a peak, a mass relative to that peak and a weighted
mean. Negative infinity drops a group without subtractive cancellation.
Replaying a trial needs only the groups, independent of context length.
"""

from __future__ import annotations
import torch
from .attention import KeyPrediction, _tag, _floating
from .graft import _require
from .systems import finite


class GroupSweep:
    """A compact summary of one or more frozen attention rows.

    scores [rows, keys], values [keys, width] or [rows, keys, width],
    groups int64 [keys] or [rows, keys] in [0, count). Mask invisible
    keys in scores with -inf. A row may be missing some groups. No trial
    can enable a previously invisible key. Storage is float64. max_bytes
    excludes caller inputs, library scratch and earlier returned results.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, scores, values, groups, count, *, max_bytes=512 * 1024**2):
        _require(
            isinstance(scores, torch.Tensor)
            and scores.is_floating_point()
            and scores.ndim == 2
            and min(scores.shape) > 0
            and isinstance(values, torch.Tensor)
            and values.ndim in (2, 3)
            and scores.device == values.device
            and type(count) is int
            and count > 0
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid group geometry",
        )
        n, k = scores.shape
        d = values.size(-1)
        _require(
            _floating(values, values.ndim)
            and values.shape in ((k, d), (n, k, d))
            and isinstance(groups, torch.Tensor)
            and groups.dtype == torch.long
            and groups.shape in ((k,), (n, k))
            and groups.min() >= 0
            and groups.max() < count,
            "invalid values or groups",
        )
        self._limit = max_bytes
        self._reserved = 8 * n * count * (d + 2)
        # Bound the live data when materials are shared between rows.
        row = 8 * (k * 10 + count * (3 + d * 2))
        spare = max_bytes - self._reserved - row
        _require(spare >= 8 * (4 * d + 16), "group summary exceeds budget")
        chunk = min(k, spare // (8 * (4 * d + 16)))
        self._peak = torch.full((n, count), -torch.inf, dtype=torch.double, device=scores.device)
        self._mass = self._peak.new_zeros((n, count))
        self._means = self._peak.new_zeros((n, count, d))

        def prepare(i):
            x = scores[i].double()
            group = (groups if groups.ndim == 1 else groups[i]).to(scores.device)
            v = values if values.ndim == 2 else values[i]
            _require(
                not x.isnan().any() and not x.isposinf().any() and x.isfinite().any(),
                "invalid scores or all keys masked",
            )
            p = self._peak[i]
            p.scatter_reduce_(0, group, x, "amax")
            rel = (x - p.nan_to_num(neginf=0.0)[group]).exp()
            total = self._mass[i]
            total.scatter_add_(0, group, rel)
            alpha = rel / total.clamp_min(1.0)[group]
            for j in range(0, k, chunk):
                take = slice(j, j + chunk)
                self._means[i].index_add_(0, group[take], v[take].double() * alpha[take, None])

        for i in range(n):
            prepare(i)
        _require(finite(self._means) and finite(self._mass), "group summary overflow")
        self._version = self._stamp()

    def _stamp(self):
        return tuple(_tag(t) for t in (self._peak, self._mass, self._means))

    @property
    def stored_bytes(self):
        return self._reserved

    @torch.no_grad()
    def evaluate(self, rows, offsets, *, add=None):
        """Independent trials. Use one row index and one vector of offsets
        per trial. Optional add [trials, groups, width] shifts the values
        of all keys in each group. Returns mean and group probabilities.
        """
        _require(self._stamp() == self._version, "changed group statistics")
        n, g, d = self._means.shape
        _require(
            isinstance(rows, torch.Tensor)
            and rows.dtype == torch.long
            and rows.ndim == 1
            and len(rows) > 0
            and rows.min() >= 0
            and rows.max() < n
            and isinstance(offsets, torch.Tensor)
            and offsets.is_floating_point()
            and offsets.shape == (len(rows), g),
            "invalid request",
        )
        t = len(rows)
        reserve = 8 * t * (g * 9 + d * 3 + 3)
        work = 8 * (g * (d * (3 if add is not None else 1) + 10) + d + 6)
        left = self._limit - self._reserved - reserve
        _require(left >= work, "group sweep exceeds budget")
        block = min(t, left // work)
        _require(
            not offsets.isnan().any()
            and not offsets.isposinf().any()
            and (add is None or (_floating(add, 3) and add.shape == (t, g, d))),
            "bad group intervention",
        )
        rows = rows.to(self._peak.device)
        delta = offsets.to(self._peak)
        peaks = self._peak.index_select(0, rows)
        live = peaks.isfinite() & delta.isfinite()
        # The reference shift is per trial. Work with the largest finite
        # *surviving* peak, even after deleting all higher groups.
        _require(live.any(1).all(), "no surviving keys")
        x = peaks.masked_fill(~live, -torch.inf)
        z = delta.masked_fill(~live, -torch.inf)
        logits = (x - x.amax(1, keepdim=True)) + (z - z.amax(1, keepdim=True))
        _require((logits.isfinite() == live).all(), "offset overflow")
        strength = (logits - logits.amax(1, keepdim=True)).exp()
        strength *= self._mass.index_select(0, rows)
        prob = strength / strength.sum(1, keepdim=True)
        if n == 1 and add is None:
            y = prob @ self._means[0]
            _require(finite(y) and finite(prob), "group prediction overflow")
            return KeyPrediction(y, prob)
        y = self._means.new_empty((t, d))
        for i in range(0, t, block):
            sl = slice(i, i + block)
            means = (
                self._means[0].expand(len(rows[sl]), -1, -1)
                if n == 1
                else self._means.index_select(0, rows[sl])
            )
            if add is not None:
                means = means + add[sl].to(means)
            torch.bmm(prob[sl, None], means, out=y[sl, None])
            del means
        _require(finite(y) and finite(prob), "group prediction overflow")
        return KeyPrediction(y, prob)
