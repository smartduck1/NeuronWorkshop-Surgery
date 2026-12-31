"""Score many last-projection edits against the entire vocabulary.

Capture from a fixed hidden-state panel. Only selected output rows may change.
The maximum, runner-up against each target and optional log partition of all
unchanged rows are sufficient. The comparison is algebraically exact for a
linear output, subject to floating-point differences between kernel shapes.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import math
import torch
from torch import nn
from .graft import _require, _ids, Surgery
from .systems import finite


def _numeric(t, ndim, reason):
    _require(
        isinstance(t, torch.Tensor) and t.is_floating_point() and t.ndim == ndim and finite(t),
        reason,
    )


def fingerprint(*items):
    """Stream a digest in bounded chunks even for a GPU-resident projection."""
    h = sha256()
    for t in items:
        if t is None:
            h.update(b"none")
            continue
        h.update(str((tuple(t.shape), t.dtype)).encode())
        part = t.detach().contiguous().reshape(-1).view(torch.uint8)
        for z in part.split(8 * 1024**2):
            h.update(memoryview(z.cpu().numpy()))
    return h.hexdigest()


@dataclass(frozen=True)
class Decisions:
    # Every matrix is [candidates, cases].
    winner: torch.Tensor
    margin: torch.Tensor
    loss: torch.Tensor | None
    top_gap: torch.Tensor

    def summarize(self, truth, *, reference, required=None, min_gap=0.0):
        """Summarize each candidate without equating a different wrong word with a loss."""
        w = self.winner
        _require(
            w.ndim == 2
            and min(w.shape) > 0
            and truth.shape == reference.shape == (w.size(1),)
            and truth.dtype == reference.dtype == torch.long
            and w.device == truth.device == reference.device,
            "aligned reference, labels and decisions required",
        )
        old = reference.eq(truth)
        must = old
        if required is not None:
            _require(
                required.dtype == torch.bool
                and required.shape == old.shape
                and required.device == w.device,
                "invalid protected cases",
            )
            must = old | required
        _require(
            math.isfinite(min_gap)
            and min_gap >= 0
            and finite(self.margin)
            and finite(self.top_gap),
            "invalid precision floor or scores",
        )
        correct = w.eq(truth)
        wins = correct & ~old
        missing = ~correct & must
        unstable = self.top_gap.le(min_gap)
        return dict(
            correct=correct.sum(1),
            won=wins.sum(1),
            lost=(~correct & old).sum(1),
            missing=missing.sum(1),
            changes=w.ne(reference).sum(1),
            close=unstable.sum(1),
            worst=self.margin.amin(1),
            eligible=~missing.any(1) & wins.any(1) & ~unstable.any(1),
        )


def _selected(hidden, weight, group):
    flat = weight.flatten(0, 1)
    n = len(hidden)
    if group:
        # More than one block prevents a reduce-precision single GEMM
        # dispatch for small candidate sets on some CUDA libraries.
        k = group
        groups = max(2, (len(flat) + k - 1) // k)
        if groups * k > len(flat):
            flat = torch.nn.functional.pad(flat, (0, 0, 0, groups * k - len(flat)))
        z = torch.bmm(hidden.expand(groups, -1, -1), flat.view(groups, k, -1).transpose(1, 2))
        z = z.transpose(0, 1).reshape(n, -1)[:, : weight.size(0) * weight.size(1)]
    else:
        z = torch.nn.functional.linear(hidden, flat)
    z = z.reshape(n, len(weight), -1).transpose(0, 1)
    return z


class Readout:
    """Snapshot of one finite, unmodified Linear tail and the complete input panel.

    The frozen data is independent of the model after capture. Use check_source()
    when turning a screen result into a trial. Always re-evaluate the whole model.
    """

    @torch.no_grad()
    def __init__(
        self,
        layer,
        hidden,
        truth,
        rows,
        *,
        chunk=128,
        loss=True,
        identity=None,
        token_scale=False,
        proof="sha256",
        group=None,
    ):
        self.token_scale = token_scale
        scale = self._validate_layer(layer)
        _require(
            type(chunk) is int and chunk > 0 and type(loss) is bool, "invalid chunk or loss setting"
        )
        W = layer.weight
        _require(proof in ("sha256", "copy"), "unknown source verification mode")
        if group is None:
            group = 256 if W.is_cuda and W.dtype in (torch.float16, torch.bfloat16) else 0
        _require(type(group) is int and 0 <= group <= 8192, "invalid projection group size")
        self.group = group
        self.proof = proof
        _numeric(hidden, 2, "expected a finite case by feature matrix")
        _require(
            hidden.size(1) == layer.in_features
            and len(hidden) > 0
            and hidden.dtype == W.dtype
            and hidden.device == W.device
            and W.is_contiguous(),
            "activation/weight mismatch",
        )
        self.rows = _ids(rows, layer.out_features).to(W.device)
        _require(
            len(self.rows) < layer.out_features and (self.rows[1:] > self.rows[:-1]).all(),
            "use increasing output IDs and leave one row fixed",
        )
        _require(
            truth.shape == (len(hidden),)
            and truth.dtype == torch.long
            and truth.device == W.device
            and truth.min() >= 0
            and truth.max() < layer.out_features,
            "bad vocabulary targets",
        )
        self.identity = identity
        self.hidden = hidden.detach().contiguous().clone()
        self.truth = truth.detach().clone()
        self.columns = layer.out_features
        self.compute = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        self.weight = W.index_select(0, self.rows)
        self.bias = None if layer.bias is None else layer.bias.index_select(0, self.rows)
        self.scale = None if scale is None else scale[self.rows]
        self.source = (
            fingerprint(W, layer.bias, scale)
            if proof == "sha256"
            else tuple(
                v.detach().clone() if v is not None else None for v in (W, layer.bias, scale)
            )
        )
        self.cases = fingerprint(self.hidden, self.truth, self.rows)
        parts = {}

        def add(k, v):
            parts.setdefault(k, []).append(v)

        for i, h in enumerate(self.hidden.split(chunk)):
            y = self.truth[i * chunk : (i + 1) * chunk]
            z = layer(h).to(self.compute)
            if self.token_scale:
                raw = torch.nn.functional.linear(h, W, layer.bias)
                _require(torch.equal(z, raw.float() * scale), "unsupported output transform")
            _require(finite(z), "nonfinite source logits")
            ix = torch.arange(len(y), device=y.device)
            add("baseline", z.argmax(1))
            add("target", z[ix, y])
            add("calibration", z[:, self.rows])
            z[:, self.rows] = -torch.inf
            if loss:
                add("partition", torch.logsumexp(z, dim=1))
            fixed, index = z.max(1)
            add("fixed", fixed)
            add("index", index)
            z[ix, index] = -torch.inf
            add("second", z.amax(1))
            # Alternate fixed competitor when the old winner is the target.
        for k, v in parts.items():
            setattr(self, k, torch.cat(v))
        self.use_loss = loss
        self.others = torch.where(self.index == self.truth, self.second, self.fixed)
        self.slot = torch.searchsorted(self.rows, self.truth).clamp_max_(len(self.rows) - 1)
        self.chosen = self.rows[self.slot] == self.truth
        self._gold = self.truth[:, None] == self.rows[None, :]
        self._idx = torch.arange(len(self.truth), device=W.device)
        _require(
            self._same_source(layer, self._validate_layer(layer)),
            "projection changed during capture",
        )
        # A different GEMM shape can change the reduction order. Check every
        # captured output in the no-op control without relying on word equality.
        check = self._project(self.weight[None], None)[0].to(self.compute)
        if self.token_scale:
            check = check * self.scale
        diff = (check - self.calibration).abs()
        self.calibration_mismatches = int(diff.count_nonzero())
        self.calibration_error = float(diff.max())
        _require(finite(diff), "nonfinite calibration")

    def _same_source(self, layer, scale):
        source = (layer.weight, layer.bias, scale)
        if self.proof == "sha256":
            return self.source == fingerprint(*source)
        return all(
            (a is None and b is None)
            or (
                a is not None
                and b is not None
                and a.dtype == b.dtype
                and a.device == b.device
                and torch.equal(a, b)
            )
            for a, b in zip(self.source, source)
        )

    def _validate_layer(self, layer):
        _require(
            type(self.token_scale) is bool
            and isinstance(layer, nn.Linear)
            and not layer.training
            and not layer._forward_hooks
            and not layer._forward_pre_hooks,
            "eval Linear without hooks required",
        )
        if not self.token_scale:
            _require(type(layer) is nn.Linear, "custom projection needs an explicit adapter")
            return None
        vector = getattr(layer, "logit_scale", None)
        factor = getattr(layer, "logit_scale_factor", None)
        _require(
            isinstance(vector, torch.Tensor)
            and vector.shape == (layer.out_features,)
            and vector.device == layer.weight.device
            and type(factor) in (float, int)
            and math.isfinite(factor)
            and layer.bias is None
            and layer.weight.dtype != torch.float64,
            "expected a bias-free token-scaled output",
        )
        scale = vector.detach().float() * factor
        _require(finite(scale), "invalid token scale")
        return scale

    def check_source(self, layer, hidden=None, truth=None, *, identity=None):
        scale = self._validate_layer(layer)
        _require(
            layer.weight.device == self.weight.device
            and identity == self.identity
            and self._same_source(layer, scale),
            "stale or incompatible readout",
        )
        _require((hidden is None) == (truth is None), "provide both inputs and targets")
        if hidden is not None:
            _require(
                self.cases == fingerprint(hidden, truth, self.rows), "changed panel or ordering"
            )
        _require(
            self.cases == fingerprint(self.hidden, self.truth, self.rows), "modified input snapshot"
        )
        return True

    @torch.no_grad()
    def _result(self, z):
        z = z.to(self.compute)
        if self.token_scale:
            z = z * self.scale
        _require(finite(z), "nonfinite edited logits")
        peak, at = z.max(2)
        word = self.rows[at]
        use = (peak > self.fixed) | ((peak == self.fixed) & (word < self.index))
        best = torch.where(use, word, self.index)
        selected = z[:, self._idx, self.slot]
        score = torch.where(self.chosen, selected, self.target)
        competitor = torch.maximum(self.others, z.masked_fill(self._gold, -torch.inf).amax(2))
        margin = score - competitor
        runner = z.scatter(2, at[..., None], -torch.inf).amax(2)
        other = torch.where(
            use, torch.maximum(runner, self.fixed), torch.maximum(self.second, peak)
        )
        gap = torch.maximum(peak, self.fixed) - other
        ce = None
        if self.use_loss:
            ce = torch.logaddexp(self.partition, torch.logsumexp(z, 2)) - score
            _require(finite(ce), "loss overflow")
        _require(finite(margin) and finite(gap), "gap overflow")
        return Decisions(best, margin, ce, gap)

    def _project(self, weight, bias):
        z = _selected(self.hidden, weight, self.group)
        if bias is not None:
            _numeric(bias, 2, "need finite biases")
            _require(
                self.bias is not None
                and bias.shape == weight.shape[:2]
                and bias.dtype == weight.dtype
                and bias.device == weight.device,
                "bias mismatch",
            )
            z = z + bias[:, None, :]
        elif self.bias is not None:
            z = z + self.bias
        return z

    @torch.no_grad()
    def score(self, weight, bias=None):
        """weight [candidates, changed rows, hidden width], in the stored format."""
        _numeric(weight, 3, "expected a batch of finite replacement rows")
        _require(
            weight.shape[1:] == self.weight.shape
            and weight.device == self.weight.device
            and weight.dtype == self.weight.dtype,
            "weight batch shape, device or dtype",
        )
        return self._result(self._project(weight, bias))

    @torch.no_grad()
    def rank_one(self, left, right):
        """Project rank-one updates without materializing each whole weight matrix.

        This predicts additions in compute precision. To include storage rounding
        call score() with the materialized, rounded finalists as well.
        """
        _numeric(left, 2, "invalid output factors")
        _numeric(right, 2, "invalid input factors")
        _require(
            left.shape == (len(right), len(self.rows))
            and right.shape[1] == self.hidden.size(1)
            and left.device == right.device == self.hidden.device,
            "factor mismatch",
        )
        h = self.hidden.to(self.compute)
        base = h @ self.weight.to(self.compute).T
        if self.bias is not None:
            base = base + self.bias.to(self.compute)
        z = (
            base[None]
            + (right.to(self.compute) @ h.T)[:, :, None] * left.to(self.compute)[:, None, :]
        )
        return self._result(z)

    def batches(self, weight, bias=None, *, batch=32):
        _require(
            type(batch) is int
            and batch > 0
            and len(weight) > 0
            and (bias is None or len(bias) == len(weight)),
            "bad candidate grouping",
        )
        for a in range(0, len(weight), batch):
            s = slice(a, a + batch)
            yield a, self.score(weight[s], None if bias is None else bias[s])

    def plan(self, model, name, weight, bias=None, *, identity=None):
        """Stage a finalist for a real whole-model trial. Does not apply it."""
        layer = model.get_submodule(name)
        self.check_source(layer, identity=identity)
        _require(
            weight.shape == self.weight.shape and weight.dtype == self.weight.dtype,
            "invalid finalist",
        )
        prefix = f"{name}." if name else ""
        plan = Surgery(model).stage(prefix + "weight", 0, self.rows, weight)
        if bias is not None:
            _require(
                self.bias is not None
                and bias.shape == self.bias.shape
                and bias.dtype == self.bias.dtype,
                "bad bias",
            )
            plan.stage(prefix + "bias", 0, self.rows, bias)
        return plan
