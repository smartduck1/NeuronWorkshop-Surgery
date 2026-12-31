"""Explain margin drift across a family of real forward replays.

Trace a *fixed* good versus bad contrast with an available local predictor.
The strongest acceptable label can switch and so can the strongest rival.
Account for both changes, after aligning each schedule by unique case ID.
A switch is a measured change in competitors, not a causal diagnosis of
the hidden circuit. No answer is graded by token change alone. The caller
supplies the valid labels and is responsible for their semantics.
"""

from __future__ import annotations
from dataclasses import dataclass, fields
import math
from collections.abc import Mapping
import torch
from .object_store import require
from .systems import finite


def _ids(x, n=None, m=1):
    return (
        isinstance(x, torch.Tensor)
        and x.dtype == torch.long
        and x.ndim == m
        and (
            x.device.type == "cpu"
            and x.layout == torch.strided
            and x.numel() > 0
            and (n is None or len(x) == n)
        )
    )


def _numbers(x, shape):
    return (
        isinstance(x, torch.Tensor)
        and x.is_floating_point()
        and x.device.type == "cpu"
        and (tuple(x.shape) == tuple(shape) and finite(x))
    )


def _allowed(y, n):
    if _ids(y, n):
        return y[:, None]
    require(_ids(y, n, 2), "provide one or more accepted labels per item")
    return y


def _validate(y):
    require(bool((y >= -1).all()) and bool((y[:, 0] >= 0).all()), "empty or invalid answer set")
    a, b = y[:, :-1], y[:, 1:]
    require(
        bool(((b == -1) | ((a >= 0) & (a < b))).all()),
        "sort unique labels and pad on the right with -1",
    )


@dataclass(frozen=True)
class Observation:
    """All fields are CPU tensors. Reference is a fixed [n,2] of labels.

    Margin is the highest allowed score minus the highest rejected score.
    Frozen is the score difference of the fixed pair. Credit is the
    increase from the fixed allowed label to the strongest allowed label.
    Rival cost follows by subtraction. Use from_logits to construct this
    directly, or single for stored single-answer margins.
    """

    ids: torch.Tensor
    allowed: torch.Tensor
    choice: torch.Tensor
    positive: torch.Tensor
    rival: torch.Tensor
    reference: torch.Tensor
    margin: torch.Tensor
    frozen: torch.Tensor
    credit: torch.Tensor

    def ordered(self):
        """Validate and copy rows in deterministic ID order."""
        require(_ids(self.ids), "need nonempty CPU int64 identities")
        n = len(self.ids)
        s, order = self.ids.sort()
        require(not bool((s[1:] == s[:-1]).any()), "duplicate case identities")
        require(
            _ids(self.allowed, n, 2)
            and _ids(self.reference, n, 2)
            and self.reference.size(1) == 2
            and all(
                _ids(x, n) and bool((x >= 0).all())
                for x in (self.choice, self.positive, self.rival)
            )
            and all(_numbers(x, (n,)) for x in (self.margin, self.frozen, self.credit)),
            "bad observation shape",
        )
        _validate(self.allowed)
        require(
            bool((self.reference >= 0).all())
            and all(
                bool((self.allowed == t[:, None]).any(1).all())
                for t in (self.positive, self.reference[:, 0])
            )
            and not any(
                bool((self.allowed == t[:, None]).any()) for t in (self.rival, self.reference[:, 1])
            ),
            "reference or competitor crossed the acceptance boundary",
        )
        yes = self.choice == self.positive
        require(
            bool((yes | (self.choice == self.rival)).all())
            and bool(torch.where(yes, self.margin >= 0.0, self.margin <= 0.0).all()),
            "decision and sign disagree",
        )
        q = self.credit.double()
        tax = self.frozen.double() + q - self.margin.double()
        eps = (
            8.0
            * torch.finfo(torch.float64).eps
            * (self.margin.double().abs() + self.frozen.double().abs() + q)
        )
        require(
            finite(tax)
            and finite(eps)
            and bool((q >= 0.0).all())
            and bool(((self.positive != self.reference[:, 0]) | (q == 0.0)).all())
            and bool((tax >= -eps).all())
            and bool(((self.rival != self.reference[:, 1]) | (tax.abs() <= eps)).all()),
            "inconsistent fixed contrast or label changes",
        )
        return Observation(*(getattr(self, x.name).detach()[order] for x in fields(self)))

    @property
    def cost(self):
        """Score increase from the fixed rival to the strongest rival."""
        value = (self.frozen.double() + self.credit.double() - self.margin.double()).clamp_min(0.0)
        return torch.where(self.rival == self.reference[:, 1], 0.0, value)

    @property
    def correct(self):
        return self.choice == self.positive

    @classmethod
    def single(cls, ids, labels, choice, rival, margin, reference_rival, contrast):
        """Adapt a stored one-label trace. Require consistent per-case anchors."""
        require(_ids(labels) and _ids(reference_rival, len(labels)), "invalid reference labels")
        return cls(
            ids,
            labels[:, None],
            choice,
            labels,
            rival,
            torch.stack((labels, reference_rival), 1),
            margin,
            contrast,
            torch.zeros_like(margin),
        ).ordered()

    @classmethod
    @torch.no_grad()
    def from_logits(cls, ids, logits, labels, *, reference=None, max_bytes=512 * 1024**2):
        """Measure a vocabulary matrix. Accept sorted [N,K] labels padded with -1.

        Reference pairs must follow the current batch order. Return rows
        sorted by ID. Ties follow the lowest label as in torch.argmax.
        max_bytes limits temporary tensor workspace, excluding inputs.
        """
        require(
            _ids(ids)
            and isinstance(logits, torch.Tensor)
            and logits.ndim == 2
            and logits.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            and logits.size(0) == len(ids)
            and logits.size(1) > 1
            and finite(logits),
            "invalid logits",
        )
        n, v = logits.shape
        ok = _allowed(labels, n)
        _validate(ok)
        require(
            type(max_bytes) is int
            and max_bytes >= logits.numel() * logits.element_size() + 64 * ok.numel() + 768 * n
            and bool((ok < v).all())
            and bool(((ok >= 0).sum(1) < v).all()),
            "vocabulary or workspace exceeded",
        )
        good = ok.to(logits.device)
        row = torch.arange(n, device=logits.device)
        accepted = logits.gather(1, good.clamp_min(0))
        accepted.masked_fill_(good < 0, -torch.inf)
        high = good[row, accepted.argmax(1)]
        rejected = logits.clone()
        # Repeated values below padding should mask the first accepted
        # label as well. No scatter uses -1 as an actual label.
        rejected.scatter_(1, torch.where(good >= 0, good, good[:, :1]), -torch.inf)
        bad = rejected.argmax(1)
        choice = logits.argmax(1).cpu()
        if reference is None:
            reference = torch.stack([high, bad], 1).cpu()
        require(
            _ids(reference, n, 2)
            and reference.size(1) == 2
            and bool(((reference >= 0) & (reference < v)).all()),
            "invalid fixed pair",
        )
        pair = reference.to(logits.device)
        a, b = logits[row, high].double(), logits[row, bad].double()
        x, y = logits[row, pair[:, 0]].double(), logits[row, pair[:, 1]].double()
        return cls(
            ids,
            ok,
            choice,
            high.cpu(),
            bad.cpu(),
            reference,
            (a - b).cpu(),
            (x - y).cpu(),
            (a - x).cpu(),
        ).ordered()

    def fixed_for(self, ids):
        """Gather the saved fixed pairs for a reordered batch."""
        require(_ids(ids), "invalid requested cases")
        bank = self.ordered()
        ix = torch.searchsorted(bank.ids, ids.contiguous())
        require(
            bool((ix < len(bank.ids)).all()) and torch.equal(bank.ids[ix], ids),
            "reference does not include every requested case",
        )
        return bank.reference[ix]


@dataclass(frozen=True)
class Trace:
    """Aligned tensors of shape [schedules,cases]. Terms are additive.

    End minus start equals forecast + residual + credit - cost within
    rounding. Credit and cost below are changes in the respective quantities
    between before and after, so either can be negative.
    """

    schedules: tuple[str, ...]
    ids: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    predicted: torch.Tensor | None
    fixed: torch.Tensor
    credit: torch.Tensor
    cost: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    changed: torch.Tensor
    runner_changed: torch.Tensor
    minimum: torch.Tensor

    @property
    def residual(self):
        return None if self.predicted is None else self.fixed - self.predicted

    @property
    def delta(self):
        return self.end - self.start

    @property
    def failures(self):
        return (self.before & ~self.after) | (self.before & (self.end < self.minimum))

    @property
    def stable_wins(self):
        """A win must be newly correct on every layout to count here."""
        return ((~self.before) & self.after).all(0)

    def report(self, targets=None):
        """Summarize unique cases separately from repeated observations.

        Targets are IDs. The last two fields describe stronger margins
        on targets only. A positive lead change alone is not a task gain.
        """
        d = self.delta
        failed = self.failures
        wins = ~self.before & self.after
        lost = self.before & ~self.after
        drift = d.amax(0) - d.amin(0)
        require(finite(drift), "layout difference overflow")
        out = dict(
            cases=len(self.ids),
            layouts=len(self.schedules),
            observations=d.numel(),
            before=int(self.before.sum()),
            after=int(self.after.sum()),
            lost=int(lost.sum()),
            any_loss=int(lost.any(0).sum()),
            new=int(wins.sum()),
            all_new=int(self.stable_wins.sum()),
            valid_changes=int((self.changed & self.before & self.after).sum()),
            changed_rivals=int(self.runner_changed.sum()),
            violations=int(failed.sum()),
            failed_ids=int(failed.any(0).sum()),
            sensitive_ids=int((failed.any(0) & ~failed.all(0)).sum()),
            stronger=int((d > 0.0).sum()),
            weaker=int((d < 0.0).sum()),
            reversals=int(((d.amin(0) < 0.0) & (d.amax(0) > 0.0)).sum()),
            worst=float(d.min()),
            best=float(d.max()),
            spread=float(drift.max()),
            min_before=float(self.start.min()),
            min_after=float(self.end.min()),
            safe_on_replays=not bool(failed.any()),
        )
        if self.predicted is not None:
            expected = self.start + self.predicted
            residual = self.residual
            out.update(
                predicted_safe_failures=int((failed & (expected >= self.minimum)).sum()),
                max_fixed_error=float(residual.abs().max()),
                sign_disagreements=int(
                    (
                        ((self.predicted > 0.0) & (d < 0.0)) | ((self.predicted < 0.0) & (d > 0.0))
                    ).sum()
                ),
            )
        if targets is not None:
            require(
                isinstance(targets, (list, tuple))
                and targets
                and all(type(k) is int for k in targets)
                and len(set(targets)) == len(targets),
                "provide distinct target IDs",
            )
            take = torch.isin(self.ids, torch.tensor(targets, dtype=torch.long))
            require(int(take.sum()) == len(targets), "unknown target")
            tg = d[:, take]
            out.update(
                targets=len(targets),
                target_improved_all=int((tg > 0.0).all(0).sum()),
                worst_target=float(tg.min()),
            )
        return out

    def cases(self, *, violations=True, limit=10):
        """Inspect the weakest guard slack first, with every signed contribution."""
        require(
            type(violations) is bool and type(limit) is int and limit > 0, "invalid detail controls"
        )
        rows = self.failures if violations else torch.ones_like(self.before)
        priority = (self.end - self.minimum).masked_fill(~rows, torch.inf).flatten()
        take = torch.argsort(priority, stable=True)[: min(limit, int(rows.sum()))]
        records = []
        for index in take.tolist():
            i, j = divmod(index, len(self.ids))
            row = dict(
                layout=self.schedules[i],
                case=int(self.ids[j]),
                start=float(self.start[i, j]),
                end=float(self.end[i, j]),
                minimum=float(self.minimum[i, j]),
                was_right=bool(self.before[i, j]),
                right=bool(self.after[i, j]),
                changed=bool(self.changed[i, j]),
                rival_changed=bool(self.runner_changed[i, j]),
                fixed=float(self.fixed[i, j]),
                answer_credit=float(self.credit[i, j]),
                rival_cost=float(self.cost[i, j]),
            )
            if self.predicted is not None:
                row.update(predicted=float(self.predicted[i, j]), error=float(self.residual[i, j]))
            records.append(row)
        return records


@torch.no_grad()
def trace(
    previous, current, *, max_loss=0.1, forecast=None, forecast_ids=None, max_bytes=512 * 1024**2
):
    """Require the same layouts and case IDs in both mappings.

    forecast is either [cases] in forecast_ids order for every layout, or
    a complete {layout: [cases]} mapping in that same order. Protect each
    initially correct decision *and* its lead, including the outcome of ties.
    Pass zero to disallow any drop in a correct decision's lead.
    """
    require(
        isinstance(previous, Mapping)
        and previous
        and isinstance(current, Mapping)
        and all(type(k) is str and k for k in previous)
        and set(previous) == set(current)
        and type(max_loss) in (int, float)
        and math.isfinite(max_loss)
        and 0.0 <= max_loss <= 1.0
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid replay setup",
    )
    schedules = tuple(previous)
    first = previous[schedules[0]]
    require(
        isinstance(first, Observation)
        and _ids(first.ids)
        and _ids(first.allowed, len(first.ids), 2),
        "need a valid observation per layout",
    )
    n = len(first.ids)
    require(
        n * len(schedules) * (768 + 32 * first.allowed.size(1)) <= max_bytes,
        "trace workspace exceeded",
    )
    anchor = first.ordered()

    def collect(z):
        require(
            isinstance(z, Observation) and z.allowed.shape == anchor.allowed.shape,
            "incompatible observation",
        )
        item = z.ordered()
        require(
            all(
                torch.equal(getattr(item, k), getattr(anchor, k))
                for k in ("ids", "allowed", "reference")
            ),
            "different case IDs, answer sets, or fixed references",
        )
        return item

    pairs = [(collect(previous[k]), collect(current[k])) for k in schedules]
    forecast_values = None
    if forecast is not None:
        require(_ids(forecast_ids, n), "attach IDs to pre-edit predictions")
        case_ids, order = forecast_ids.sort()
        require(torch.equal(case_ids, anchor.ids), "different forecast IDs")
        if isinstance(forecast, Mapping):
            require(set(forecast) == set(schedules), "forecast layout missing")
            predicted = [forecast[k] for k in schedules]
        else:
            predicted = [forecast] * len(schedules)
        require(all(_numbers(z, (n,)) for z in predicted), "invalid predictions")
        forecast_values = torch.stack([z.double()[order] for z in predicted])
    else:
        require(forecast_ids is None, "IDs but no predictions")

    def apply(fn):
        return torch.stack([fn(a, b) for a, b in pairs])

    start = apply(lambda a, b: a.margin.double())
    end = apply(lambda a, b: b.margin.double())
    fixed = apply(lambda a, b: b.frozen.double() - a.frozen.double())
    credit = apply(lambda a, b: b.credit.double() - a.credit.double())
    cost = apply(lambda a, b: b.cost - a.cost)
    minimum = start * (1.0 - max_loss)
    require(
        all(finite(q) for q in (end - start, end - minimum, fixed, credit, cost))
        and (
            forecast_values is None
            or finite(fixed - forecast_values)
            and finite(start + forecast_values)
        ),
        "replay differences overflowed",
    )
    return Trace(
        schedules,
        anchor.ids,
        start,
        end,
        forecast_values,
        fixed,
        credit,
        cost,
        apply(lambda a, b: a.correct),
        apply(lambda a, b: b.correct),
        apply(lambda a, b: a.choice != b.choice),
        apply(lambda a, b: a.rival != b.rival),
        minimum,
    )
