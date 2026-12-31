"""Predict *where* a final projection edit first changes greedy generation.

A single native rollout provides the hidden states, original tokens, the
strongest untouched competitor, and editable scores. For every trial,
answer only up to the earliest changed decision. Everything after it is
unknown without another forward pass. Never grade a speculative suffix.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from .graft import _require, _ids
from .systems import finite
from .readout import _selected, Readout, fingerprint


def _tag(x):
    return (
        id(x),
        x._version,
        x.stride(),
        x.storage_offset(),
        x.data_ptr(),
        x.shape,
        x.device,
        x.dtype,
    )


def _first(mask):
    return torch.where(mask.any(-1), mask.long().argmax(-1), -1)


@dataclass(frozen=True)
class Forks:
    step: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    batch_step: torch.Tensor
    uncertain: torch.Tensor

    def counts(self):
        return dict(
            candidates=len(self.step),
            streams=self.step.size(1),
            batch_changes=int((self.batch_step >= 0).sum()),
            changed=int((self.step >= 0).sum()),
            near_tie=int((self.uncertain >= 0).sum()),
        )


def _pick(logits, fixed, index, rows):
    peak, slot = logits.max(-1)
    word = rows[slot]
    use = (peak > fixed) | ((peak == fixed) & (word < index))
    return torch.where(use, word, index)


class Rollout:
    """An immutable-by-convention, unprocessed greedy trajectory.

    Constructor is internal. Use capture() and .close(generated_only).
    A token is valid through the first real stop, inclusive. For a length
    cap the tool only predicts on the observed prefix. Unchanged rows after
    *another* stream forks remain conditional on the recorded schedule.
    """

    def __init__(self, data, stops, source, group):
        self.data = data
        self.tags = {k: _tag(v) for k, v in data.items()}
        self.source = source
        self.stops = stops
        self.group = group

    def _check(self):
        _require(self.tags == {k: _tag(v) for k, v in self.data.items()}, "trajectory changed")

    @property
    def rows(self):
        self._check()
        return self.data["rows"].clone()

    @property
    def weight(self):
        self._check()
        return self.data["weight"].clone()

    def verify(self, layer, *, token_scale=False):
        """Byte-check the frozen projection before staging a finalist."""
        self._check()
        mode = _Scale(token_scale)
        scale = mode.check(layer)
        _require(self.source == fingerprint(layer.weight, layer.bias, scale), "projection drift")
        return True

    def store(self, directory, *, binding, **options):
        """Store sensitive traces locally. Keep the returned digest separately."""
        from .rollout_store import store

        return store(self, directory, binding=binding, **options)

    @staticmethod
    def restore(layer, directory, *, receipt, binding, **options):
        """Read only a trajectory matching the expected inputs and live weights."""
        from .rollout_store import restore

        return restore(layer, directory, receipt=receipt, binding=binding, **options)

    def limits(self, weights, protect, **options):
        """Explain the tightest prefix bound on each proposed output edit."""
        from .prefix_bounds import limits

        return limits(self, weights, protect, **options)

    def constrain(self, weights, protect, **options):
        """Preview bounded edits and recheck their stored dtype."""
        from .prefix_bounds import constrain

        return constrain(self, weights, protect, **options)

    def compare(self, forecast, index, generated_only):
        """Test one first-fork forecast against a complete native greedy rerun.

        Use identical batch geometry, stopping policy and generation limit.
        Analysis is per stream and for the earliest divergence of the batch.
        Changed token IDs alone say nothing about correctness.
        """
        from .coalition import forks

        self._check()
        ref = self.data["actual"].T
        _require(
            isinstance(forecast, Forks)
            and type(index) is int
            and 0 <= index < len(forecast.step)
            and forecast.step.size(1) == len(ref)
            and isinstance(generated_only, torch.Tensor)
            and generated_only.ndim == 2
            and generated_only.dtype == torch.long
            and len(generated_only) == len(ref)
            and generated_only.size(1) > 0
            and (generated_only >= 0).all(),
            "bad forecast or unaligned native rerun",
        )
        scores = forks(ref.tolist(), generated_only.tolist(), stops=self.stops)
        changes = [-1 if r["same"] else r["prefix"] for r in scores]
        expected = forecast.step[index].tolist()
        pairs = list(
            zip(forecast.before[index].tolist(), forecast.after[index].tolist(), strict=True)
        )
        bad = [
            i
            for i, q in enumerate(scores)
            if changes[i] != expected[i]
            or (not q["same"] and (q["reference"], q["candidate"]) != pairs[i])
        ]
        first = min((i for i in changes if i >= 0), default=-1)
        earliest = [i for i, k in enumerate(changes) if k == first and first >= 0]
        first_ok = (
            first == int(forecast.batch_step[index])
            and not set(bad).intersection(earliest)
            and earliest == [i for i, k in enumerate(expected) if k == first and first >= 0]
        )
        return dict(
            matched=not bad,
            earliest_matched=first_ok,
            first=first,
            changed=sum(i >= 0 for i in changes),
            observed=changes,
            mismatched=bad,
        )

    def _logits(self, weights, max_bytes):
        self._check()
        t = self.data
        h = t["hidden"]
        n, b, d = h.shape
        _require(
            isinstance(weights, torch.Tensor)
            and weights.ndim == 3
            and len(weights) > 0
            and weights.shape[1:] == t["weight"].shape
            and weights.device == h.device
            and weights.dtype == h.dtype
            and finite(weights),
            "bad candidate output rows",
        )
        items = len(weights) * weights.size(1)
        width = (
            items if not self.group else self.group * max(2, (items + self.group - 1) // self.group)
        )
        budget = 8 * (width * (d + 3 * n * b) + 18 * len(weights) * n * b + 3 * n * b * d)
        _require(type(max_bytes) is int and budget <= max_bytes, "prefix scan exceeds budget")
        z = _selected(h.flatten(0, 1), weights, self.group)
        if "bias" in t:
            z = z + t["bias"]
        z = z.to(t["observed"].dtype)
        if "scale" in t:
            z = z * t["scale"]
        _require(finite(z), "score overflow")
        return z.view(len(weights), n, b, -1)

    @torch.no_grad()
    def calibration(self, *, max_bytes=512 * 1024**2):
        """Check the no-op control. Kernel grouping can affect close decisions."""
        z = self._logits(self.weight.unsqueeze(0), max_bytes)[0]
        t = self.data
        gap = (z - t["observed"]).abs()
        valid = t["valid"]
        best = _pick(z, t["fixed"], t["index"], t["rows"])
        return dict(
            scored=int(valid.sum()),
            changed=int(((best != t["actual"]) & valid).sum()),
            score_changes=int(gap[valid].count_nonzero()),
            maximum=float(gap[valid].max()),
            complete=int((valid & torch.isin(t["actual"], t["stopset"])).any(0).sum()),
            batch=valid.size(1),
            steps=valid.size(0),
        )

    @torch.no_grad()
    def scan(self, weights, *, atol=0.0, max_bytes=512 * 1024**2):
        """Return first changed decision per stream, and first across each batch.

        Use an empirical tolerance in logit units for extra replays.
        uncertain flags any close editable-vs-editable or editable-vs-fixed
        decision through the proposed fork. A clean no-op control is useful,
        never a guarantee for new matrices. Confirm selected edits natively.
        """
        import math

        _require(
            type(atol) in (float, int) and math.isfinite(atol) and atol >= 0, "invalid tolerance"
        )
        z = self._logits(weights, max_bytes)
        t = self.data
        # Unchanged rows have exact native observations. Leave the raw
        # calibration above intact so kernel differences stay visible.
        same = (weights == t["weight"]).all(-1)
        z = torch.where(same[:, None, None, :], t["observed"][None], z)
        win = _pick(z, t["fixed"], t["index"], t["rows"])
        valid = t["valid"]
        drift = (win != t["actual"]) & valid
        first = _first(drift.transpose(1, 2))
        batch = _first(drift.any(2))

        def gather(a):
            j = first.clamp_min(0).unsqueeze(1)
            p = torch.gather(a.expand_as(win), 1, j).squeeze(1)
            return p.masked_fill(first < 0, -1)

        best, slot = z.max(-1)
        radius = (best - t["fixed"]).abs()
        if z.size(-1) > 1:
            other = z.topk(2).values[..., 1]
            radius = torch.where(best >= t["fixed"], torch.minimum(radius, best - other), radius)
        danger = _first(((radius <= atol) & valid).transpose(1, 2))
        danger.masked_fill_((first >= 0) & (danger > first), -1)
        return Forks(first, gather(t["actual"]), gather(win), batch, danger)


class _Scale:
    def __init__(self, token_scale):
        self.token_scale = token_scale

    def check(self, layer):
        return Readout._validate_layer(self, layer)


class _Log:
    def __init__(self, rows, stops, maximum, signature):
        self.rows = rows
        self.stops = stops
        self.maximum = maximum
        self.records = []
        self.signature = signature
        self.ready = None

    @torch.inference_mode(False)
    @torch.no_grad()
    def observe(self, m, args, out):
        _require(
            len(args) == 1 and isinstance(out, torch.Tensor) and isinstance(args[0], torch.Tensor),
            "need one input and a plain head result",
        )
        x = args[0]
        _require(
            x.ndim in (2, 3)
            and x.numel() > 0
            and x.size(-1) == m.in_features
            and x.dtype == m.weight.dtype
            and out.shape == (*x.shape[:-1], m.out_features)
            and out.is_floating_point()
            and out.device == x.device == m.weight.device,
            "unaligned projection",
        )
        if x.ndim == 3:
            x = x[:, -1]
            out = out[:, -1]
        _require(
            not self.records or len(self.records[0]["hidden"]) == len(x),
            "dynamic batch not supported",
        )
        estimate = 8 * (
            len(x) * (len(self.records) + 1) * (x.size(1) + len(self.rows) + 12) * 3
            + out.numel() * 2
            + m.in_features * len(self.rows)
        )
        _require(estimate <= self.maximum, "trajectory exceeds budget")
        # Store a single decision per example per forward. Defer finite
        # checks until close to avoid a GPU sync on every decoding step.
        z = out.clone()
        record = dict(
            hidden=x.detach().clone(),
            observed=z.index_select(1, self.rows),
            predicted=z.argmax(1),
            finite=torch.isfinite(z).all(1),
        )
        z[:, self.rows] = -torch.inf
        record["fixed"], record["index"] = z.max(1)
        self.records.append(record)

    @torch.inference_mode(False)
    @torch.no_grad()
    def close(self, generated_only):
        """Call after the capture context. Pass the exact generated token matrix [batch, steps]."""
        _require(self.ready is not None and self.records, "nothing complete to close")
        data = self.ready
        self.ready = None
        for name in self.records[0]:
            data[name] = torch.stack([r[name] for r in self.records])
        self.records.clear()
        x = data["hidden"]
        _require(
            isinstance(generated_only, torch.Tensor)
            and generated_only.dtype == torch.long
            and generated_only.shape == (x.size(1), x.size(0))
            and generated_only.device == x.device
            and finite(x)
            and data["finite"].all(),
            "invalid continuation or nonfinite trajectory",
        )
        actual = generated_only.detach().T.contiguous().clone()
        stopset = actual.new_tensor(self.stops)
        ended = torch.isin(actual, stopset)
        valid = ended.cumsum(0) == ended.long()
        _require(
            torch.equal(data["predicted"][valid], actual[valid]),
            "not raw greedy generation, check processors, padding, stops and step count",
        )
        data.update(actual=actual, valid=valid, stopset=stopset)
        source = self.signature
        return Rollout(data, self.stops, source, self.group)


@contextmanager
def capture(layer, rows, *, stops, token_scale=False, group=None, max_bytes=512 * 1024**2):
    """Observe one eval projection during one native generation call.

    Use one contiguous batch, no beam search, sampling, assistants, logits
    processors or external stopping. Layer output is [batch, steps, vocab]
    or [batch, vocab]. One visit corresponds to one generated token.
    Each candidate replaces only the requested rows of the output matrix.
    Inputs must stay fixed, including embeddings, biases and token scales.
    """
    mode = _Scale(token_scale)
    scale = mode.check(layer)
    w = layer.weight
    ix = _ids(rows, layer.out_features).to(w.device)
    end = _ids(stops, layer.out_features).tolist()
    if group is None:
        group = 256 if w.is_cuda and w.dtype in (torch.float16, torch.bfloat16) else 0
    _require(
        type(max_bytes) is int
        and max_bytes > 0
        and len(ix) < layer.out_features
        and (ix[1:] > ix[:-1]).all()
        and type(group) is int
        and 0 <= group <= 8192
        and finite(w)
        and (layer.bias is None or finite(layer.bias)),
        "bad output, ordering or capture settings",
    )
    signature = fingerprint(w, layer.bias, scale)
    log = _Log(ix, tuple(end), max_bytes, signature)
    log.group = group
    with layer.register_forward_hook(log.observe):
        yield log
    _require(
        signature == fingerprint(layer.weight, layer.bias, mode.check(layer)),
        "projection changed during capture",
    )
    with torch.inference_mode(False), torch.no_grad():
        data = dict(rows=ix.clone(), weight=w[ix].clone())
        if scale is not None:
            data["scale"] = scale[ix].clone()
        if layer.bias is not None:
            data["bias"] = layer.bias[ix].clone()
        log.ready = data
