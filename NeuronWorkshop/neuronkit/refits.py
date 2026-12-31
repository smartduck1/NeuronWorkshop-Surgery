"""Deletion, relabeling and regularization paths for frozen linear activation fits.

A leave-out prediction uses block elimination, without training on the omitted
targets. It does not remove those cases from any upstream features or choices.
"""

from __future__ import annotations
import math
import torch
from .graft import _require, _ids
from .systems import finite, RidgeMap


def _matrix(x, width=None):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and min(x.shape) > 0
        and x.is_floating_point()
        and (width is None or x.size(1) == width)
        and finite(x)
    )


def _match(x, y):
    _require(
        _matrix(x) and _matrix(y) and len(x) == len(y) and x.device == y.device,
        "aligned features and responses required",
    )


@torch.no_grad()
def reweight_groups(states, targets, groups, *, mean_weight=1.0):
    """Scale the group-constant part of each regression residual.

    Groups describe a nuisance shared by several examples. Weighting means
    more heavily can suppress unwanted contextual offsets. A zero weight fits
    only within-group contrasts. Never use a held-out row in these averages.
    """
    _match(states, targets)
    _require(
        isinstance(groups, torch.Tensor)
        and groups.shape == (len(states),)
        and groups.dtype == torch.long
        and groups.device == states.device
        and math.isfinite(mean_weight)
        and mean_weight >= 0,
        "bad group input",
    )
    ids, where, n = groups.unique(sorted=True, return_inverse=True, return_counts=True)
    _require(mean_weight > 0 or (n > 1).any(), "all observations eliminated")

    def blend(x):
        z = x.double()
        total = z.new_zeros((len(ids), z.size(1))).index_add_(0, where, z)
        h = z + (math.sqrt(mean_weight) - 1) * (total / n[:, None])[where]
        _require(finite(h), "group reweighting overflow")
        return h

    return blend(states), blend(targets)


class Omit:
    """One ridge fit. Remove any proper subset, including correlated groups.

    Computes and stores an N by N inverse for fast arbitrary excision. Use a
    bounded N. The returned weights are [features, outputs], float64. Compare
    to separate refits on a sample before using in ill-conditioned settings.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, states, targets, *, ridge=0.01, max_bytes=512 * 1024**2):
        _match(states, targets)
        n = len(states)
        _require(
            n >= 2 and type(max_bytes) is int and 24 * n * n <= max_bytes,
            "observation Gram, factor and inverse exceed budget",
        )
        self._model = RidgeMap(
            states, ridge, mode="dual", precision=torch.float64, max_bytes=max_bytes, checked=True
        )
        self.x = self._model.x
        self.y = targets.detach().to(dtype=torch.float64, copy=True).contiguous()
        self.Q = torch.cholesky_inverse(self._model.L)
        self.alpha = self._model._solve(self.y)
        self.weight = self.x.T @ self.alpha
        self._versions = self._snapshot()
        _require(
            finite(self.Q)
            and (self.Q.diagonal() > 0).all()
            and finite(self.weight)
            and finite(self.alpha),
            "unstable deletion fit",
        )

    def _snapshot(self):
        return [(id(z), z._version) for z in (self.x, self.y, self.Q, self.alpha, self.weight)]

    def _verify(self):
        self._model.verify()
        _require(self._versions == self._snapshot(), "deletion data changed")

    def _remove(self, indices):
        self._verify()
        idx = _ids(indices, len(self.x)).to(self.x.device)
        _require(len(idx) < len(self.x), "keep at least one training case")
        piece = self.Q.index_select(1, idx)
        core = piece.index_select(0, idx)
        residual, code = torch.linalg.solve_ex(core, self.alpha[idx])
        _require(not int(code) and finite(residual), "unstable deleted block")
        return idx, piece, residual

    @torch.no_grad()
    def remove(self, indices):
        """An exact refit, up to rounding. Returns weights and omitted predictions in supplied order."""
        idx, Q, residual = self._remove(indices)
        coefficients = self.alpha - Q @ residual
        coefficients[idx] = 0.0
        w = self.x.T @ coefficients
        predictions = self.y[idx] - residual
        _require(finite(w) and finite(predictions), "refit overflow")
        return w, predictions

    @torch.no_grad()
    def self_predictions(self):
        """Every row's prediction when it alone is absent. Useful for residual and influence checks."""
        self._verify()
        out = self.y - self.alpha / self.Q.diagonal()[:, None]
        _require(finite(out), "unstable singleton")
        return out

    @torch.no_grad()
    def group_predictions(self, groups, *, max_bytes=256 * 1024**2):
        """Predict every row after omitting *all* rows with its group ID.

        Keep all views of a photo, utterances of a speaker or rewrites of
        a question together. The upstream representation stays frozen.
        This validates the readout only. Equal-sized omitted blocks use
        one batched factorization. IDs can be negative or nonconsecutive.
        max_bytes bounds block scratch, separate from Q and the result.
        """
        self._verify()
        n = len(self.x)
        _require(
            isinstance(groups, torch.Tensor)
            and groups.dtype == torch.long
            and groups.shape == (n,)
            and type(max_bytes) is int
            and max_bytes > 0,
            "expected group ID per observation",
        )
        labels, order = torch.sort(groups.to(self.x.device), stable=True)
        counts = torch.unique_consecutive(labels, return_counts=True)[1]
        _require(len(counts) > 1, "keep at least one training group")
        if len(counts) == n:
            return self.self_predictions()
        starts = counts.cumsum(0) - counts
        pred = torch.empty_like(self.y)
        for k in torch.unique(counts).tolist():
            scratch = 8 * (5 * k * k + 4 * k * self.y.size(1) + 5 * k)
            _require(scratch <= max_bytes, "omitted group exceeds workspace")
            for at in starts[counts == k].split(max_bytes // scratch):
                ix = order[at[:, None] + torch.arange(k, device=order.device)]
                core = self.Q[ix[:, :, None], ix[:, None, :]]
                right = self.alpha[ix]
                if k == 1:
                    residual = right / core
                else:
                    L, info = torch.linalg.cholesky_ex(core)
                    _require(not info.any(), "singular omitted group")
                    residual = torch.cholesky_solve(right, L)
                pred[ix] = self.y[ix] - residual
        _require(finite(pred), "nonfinite held-group result")
        return pred

    @torch.no_grad()
    def project(self, probe):
        """Freeze a probe and prepare result changes for observation removals or new labels."""
        self._verify()
        _require(_matrix(probe, self.x.size(1)) and probe.device == self.x.device, "invalid probe")
        p = probe.double()
        influence = self._model._solve(self.x @ p.T).T.contiguous()
        base = p @ self.weight
        _require(finite(influence) and finite(base), "probe overflow")
        return Forecast(self, base, influence)


class Forecast:
    def __init__(self, fit, base, influence):
        self._fit = fit
        self.base = base
        self.influence = influence
        self._bindings = self._snapshot()

    def _snapshot(self):
        return [(id(z), z._version) for z in (self.base, self.influence)]

    def _check(self):
        self._fit._verify()
        _require(self._bindings == self._snapshot(), "probe changed")

    @torch.no_grad()
    def remove(self, indices):
        """Return the entire probe prediction after omitting a group."""
        self._check()
        idx, _, residual = self._fit._remove(indices)
        out = self.base - self.influence[:, idx] @ residual
        _require(finite(out), "removal overflow")
        return out

    @torch.no_grad()
    def relabel(self, indices, values):
        self._check()
        idx = _ids(indices, len(self._fit.x)).to(self.base.device)
        _require(
            _matrix(values, self.base.size(1))
            and len(values) == len(idx)
            and values.device == idx.device,
            "supply one replacement response per observation",
        )
        out = self.base + self.influence[:, idx] @ (values.double() - self._fit.y[idx])
        _require(finite(out), "relabeling overflow")
        return out

    def singletons(self, *, batch=128):
        """Yield (start, predictions) in [removed row, probe, output] chunks."""
        _require(type(batch) is int and batch > 0, "invalid batch size")
        self._check()
        delta = self._fit.alpha / self._fit.Q.diagonal()[:, None]
        for i, q in enumerate(delta.split(batch)):
            self._check()
            a = i * batch
            out = self.base[None] - self.influence[:, a : a + len(q)].T[:, :, None] * q[:, None, :]
            _require(finite(out), "deletion overflow")
            yield a, out


class RegularizationPath:
    """Evaluate many positive ridge parameters with one thin SVD of the design.

    Each returned element is [features,outputs] in float64. Thin SVD can
    cost more than a few Cholesky factorizations. Use on a sufficiently
    long path. This path is uncentered with no unpenalized intercept.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, states, targets, *, max_bytes=512 * 1024**2):
        _match(states, targets)
        n, d = states.shape
        _require(
            type(max_bytes) is int and 8 * min(n, d) * (n + d + targets.size(1) + 1) <= max_bytes,
            "thin factors exceed budget",
        )
        u, s, v = torch.linalg.svd(states.double(), full_matrices=False)
        self._s = s
        self._responses = u.T @ targets.double()
        self._directions = v
        _require(all(finite(z) for z in (self._s, self._responses, v)), "SVD failed")

    def solve(self, levels, *, batch=16):
        _require(type(batch) is int and batch > 0, "invalid batch")
        v = torch.as_tensor(levels, device=self._s.device, dtype=torch.float64).detach()
        _require(v.ndim == 1 and finite(v) and (v > 0).all(), "use finite positive regularizers")
        for i, c in enumerate(v.split(batch)):
            f = self._s / (self._s.square() + c[:, None])
            z = self._directions.T @ (f[:, :, None] * self._responses)
            _require(finite(z), "path overflow")
            yield i * batch, z
