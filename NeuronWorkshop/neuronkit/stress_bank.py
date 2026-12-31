"""Try every permitted receptor at each hidden state, then train the worst violations.

Supply a Transmission with ONE amplitude feature. Each counterfactual
activates exactly one destination at that amplitude, holding all native
neurons fixed. This reproduces the shared normalization. The hypothetical
pairs need not correspond to natural continuations. Separate those two
claims at evaluation. Inference uses only the resulting physical columns.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .object_store import require
from .systems import finite
from .transmit import Transmission, fit, _losses, Candidate


def _matrix(x):
    return isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_floating_point() and finite(x)


class _Trial(Transmission):
    """Reuse single-drive moments on a selection of (row,destination) pairs."""

    @torch.no_grad()
    def __init__(self, source, index, target, count):
        n = len(index)
        self.limit = source.limit
        self.device = source.device
        self.row_size = source.row_size
        self.shape = source.shape[0], count
        self.basis = source.basis
        self.gram = source.gram
        shared = {"spatial", "residual", "mapped"}
        width = sum(t.size(1) for k, t in source._m.items() if k not in shared)
        self.bytes = source.bytes + 8 * n * (width + 3 * count + source.baseline.size(1) + 5)
        require(self.bytes < self.limit, "selected comparisons exceed trial budget")
        self._m = {
            k: (t if k in shared else t.index_select(0, index)) for k, t in source._m.items()
        }
        self.f = source.f[index] * F.one_hot(target, count)
        self.constant = source.constant[index]
        self.norm2 = source.norm2[index]
        self.baseline = source.baseline[index]


@dataclass(frozen=True)
class Check:
    margin: torch.Tensor
    enabled: torch.Tensor

    def summary(self, threshold):
        require(
            type(threshold) in (int, float) and math.isfinite(threshold) and threshold > 0,
            "bad margin",
        )
        weak = (self.margin < threshold) & self.enabled
        wrong = (self.margin <= 0) & self.enabled
        values = self.margin.masked_fill(~self.enabled, torch.inf)
        return dict(
            cases=int(self.enabled.sum()),
            weak=int(weak.sum()),
            wrong=int(wrong.sum()),
            minimum=float(values.min()),
            weak_by_channel=weak.sum(0).tolist(),
            worst=values.argmin(0).tolist(),
            lowest=values.amin(0).tolist(),
        )


class Battery:
    """Cache for shared-drive trials. No caller-supplied answers at runtime.

    target [destinations,choices] is Boolean. permitted [rows,destinations]
    describes the planned interventions. Leave it out for the full product.
    The optional offset is per native row and choice. Optional appended
    rivals are held constant, so this remains a local forecast.
    """

    @torch.no_grad()
    def __init__(self, source, target, *, permitted=None, offset=None, rivals=None):
        require(
            isinstance(source, Transmission) and source.shape[1] == 1,
            "one common incoming drive required",
        )
        n, c = source.baseline.shape
        require(
            isinstance(target, torch.Tensor)
            and target.dtype == torch.bool
            and target.ndim == 2
            and len(target) > 0
            and target.shape[1] == c
            and target.device == source.device
            and target.any(1).all(),
            "invalid response classes",
        )
        count = len(target)
        require(
            permitted is None
            or (
                isinstance(permitted, torch.Tensor)
                and permitted.dtype == torch.bool
                and permitted.device == source.device
                and permitted.shape == (n, count)
                and permitted.any(0).all()
            ),
            "include trials for every destination",
        )
        require(
            offset is None
            or (_matrix(offset) and offset.shape == (n, c) and offset.device == source.device),
            "unaligned offsets",
        )
        require(
            (rivals is None and (~target).any(1).all())
            or (_matrix(rivals) and len(rivals) == n and rivals.device == source.device),
            "missing or misaligned rivals",
        )
        require(
            source.bytes
            + 8
            * (
                n * count * 6
                + 12 * n * c
                + count * c * 3
                + (0 if rivals is None else 4 * rivals.numel())
            )
            < source.limit,
            "response table exceeds budget",
        )
        self.source = source
        self.shape = source.shape[0], count
        self.target = target.clone()
        self.permitted = (
            torch.ones((n, count), dtype=torch.bool, device=source.device)
            if permitted is None
            else permitted.clone()
        )
        self.offset = None if offset is None else offset.detach().double().clone()
        self.rivals = None if rivals is None else rivals.detach().double().clone()

    def trial(self, pairs):
        """Form one differentiable system without copying hidden-width vectors."""
        require(
            isinstance(pairs, torch.Tensor)
            and pairs.dtype == torch.long
            and pairs.ndim == 2
            and pairs.shape[1] == 2
            and len(pairs)
            and pairs.device == self.source.device
            and pairs.min() >= 0
            and pairs[:, 0].max() < len(self.permitted)
            and pairs[:, 1].max() < self.shape[1],
            "bad trial indices",
        )
        index, choice = pairs.T
        require(self.permitted[index, choice].all(), "disallowed transfer")
        path = _Trial(self.source, index, choice, self.shape[1])
        return (
            path,
            self.target[choice],
            dict(
                offset=None if self.offset is None else self.offset[index],
                rivals=None if self.rivals is None else self.rivals[index],
            ),
        )

    def expand(self, coefficients):
        self._validate(coefficients)
        require(
            self.source.bytes + 8 * self.source.basis.size(0) * self.shape[1] < self.source.limit,
            "expansion over budget",
        )
        out = self.source.basis @ coefficients.double()
        require(finite(out), "nonfinite columns")
        return out

    def _validate(self, c):
        require(
            _matrix(c) and c.shape == self.shape and c.device == self.source.device,
            "wrong coefficients",
        )

    @torch.no_grad()
    def check(self, c):
        """Recheck all local alternatives. Retain one scalar gap per trial."""
        self._validate(c)
        rows = []
        for v, accepted in zip(c.T, self.target, strict=True):
            y = self.source.scores(v[:, None])
            if self.offset is not None:
                y += self.offset
            if self.rivals is not None:
                y = torch.cat([y, self.rivals], -1)
                accepted = F.pad(accepted, (0, self.rivals.size(1)))
            rows.append(_losses(y, accepted.expand_as(y)))
        margin = torch.stack(rows, 1)
        require(finite(margin), "invalid margins")
        return Check(margin, self.permitted.clone())

    @torch.inference_mode(False)
    def search(self, *, minimum, initial=None, rounds=6, add=48, limit=4096, **options):
        """Grow a single active set. Never release a failed or unverified candidate."""
        require(
            type(minimum) in (int, float)
            and math.isfinite(minimum)
            and minimum > 0
            and all(type(a) is int and a > 0 for a in (rounds, add, limit))
            and rounds <= 256
            and not {"margin", "offset", "rivals"} & options.keys(),
            "invalid search settings",
        )
        if initial is not None:
            self._validate(initial)
        c = (
            self.source.baseline.new_zeros(self.shape)
            if initial is None
            else initial.detach().double().clone()
        )
        cap = options.get("cap", 128.0)
        require(
            type(cap) in (int, float)
            and math.isfinite(cap)
            and cap > 0
            and c.norm(dim=0).max() <= cap,
            "bad coefficient cap or initial column",
        )
        self._validate(c)
        chosen = torch.zeros_like(self.permitted)
        log = []
        for i in range(rounds + 1):
            q = self.check(c)
            weak = (q.margin < minimum) & self.permitted
            mark = dict(iteration=i, selected=int(chosen.sum()), **q.summary(minimum))
            log.append(mark)
            if not weak.any():
                return Candidate(c, dict(status="feasible", trace=log, minimum=minimum))
            if i == rounds:
                break
            pool = weak & ~chosen
            gaps = q.margin.masked_fill(~pool, torch.inf)
            values, index = gaps.topk(min(len(gaps), add), dim=0, largest=False)
            keep = torch.isfinite(values)
            next_rows = index[keep]
            next_choices = keep.nonzero()[:, 1]
            if not len(next_rows):
                break
            if len(next_rows) + mark["selected"] > limit:
                left = limit - mark["selected"]
                if left <= 0:
                    break
                parts = values[keep].argsort()[:left]
                next_rows = next_rows[parts]
                next_choices = next_choices[parts]
            chosen[next_rows, next_choices] = True
            path, labels, args = self.trial(chosen.nonzero())
            attempt = fit(path, labels, margin=minimum, initial=c, **args, **options)
            mark["fit"] = attempt.report["selected"]
            if attempt.coefficients is None:
                break
            c = attempt.coefficients
        return Candidate(None, dict(status="unresolved", trace=log, minimum=minimum))
