"""Learn transformations in a sensor's coordinates and compile them into SiLU weights.

Training has start codes, action IDs and observed end codes. Ordinary inference
has only a hidden vector. The caller supplies an event direction with positive
drive on relevant hidden states and negative drive on distractors.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .graft import _require
from .systems import RidgeMap, finite


def _matrix(v):
    return (
        isinstance(v, torch.Tensor)
        and v.ndim == 2
        and min(v.shape) > 0
        and v.is_floating_point()
        and finite(v)
    )


@dataclass(frozen=True)
class Transport:
    # Sensor coordinates at the input and output can have different dimensions.
    maps: torch.Tensor
    ranks: tuple[int, ...]
    condition: tuple[float, ...]
    samples: tuple[int, ...]
    residual: tuple[float, ...]

    def record(self):
        return dict(
            shape=list(self.maps.shape),
            ranks=self.ranks,
            condition=self.condition,
            samples=self.samples,
            relative_residual=self.residual,
        )


@torch.no_grad()
def transport(before, action, after, *, orthogonal=False, rank_floor=1e-6, weight=None):
    """Fit one linear operator per demonstrated action. Reject missing excitation.

    The orthogonal option assumes a common Euclidean coordinate system. Leave
    it off for scaled or rectangular transformations. No missing dimensions
    are silently filled with the identity.
    """
    _require(
        _matrix(before)
        and _matrix(after)
        and before.device == after.device
        and len(before) == len(after),
        "need aligned finite before and after codes",
    )
    _require(
        isinstance(action, torch.Tensor)
        and action.shape == (len(before),)
        and action.dtype == torch.long
        and action.device == before.device,
        "one integer action per example",
    )
    ids = action.unique(sorted=True)
    _require(
        len(ids) > 0 and torch.equal(ids, torch.arange(len(ids), device=ids.device)),
        "expected consecutive action IDs beginning at zero",
    )
    _require(
        type(orthogonal) is bool
        and (not orthogonal or before.shape == after.shape)
        and math.isfinite(rank_floor)
        and 0 < rank_floor < 1,
        "invalid constraint or rank threshold",
    )
    if weight is not None:
        _require(
            isinstance(weight, torch.Tensor)
            and weight.shape == action.shape
            and weight.device == action.device
            and weight.is_floating_point()
            and finite(weight)
            and (weight > 0).all(),
            "positive observation weights required",
        )
    banks = []
    ranks = []
    conds = []
    counts = []
    errs = []
    for code in ids:
        mask = action == code
        x = before[mask].double()
        y = after[mask].double()
        if weight is not None:
            scale = weight[mask].double().sqrt()[:, None]
            x = x * scale
            y = y * scale
            _require(finite(x) and finite(y), "scaled codes overflow")
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        rank = int((s > rank_floor * s[0]).sum())
        _require(
            rank == x.size(1),
            f"start codes for action {int(code)} span {rank} of {x.size(1)} dimensions",
        )
        if orthogonal:
            a, energy, b = torch.linalg.svd(x.T @ y, full_matrices=False)
            _require(energy[-1] > energy[0] * rank_floor, "ambiguous orthogonal transport")
            w = a @ b
        else:
            w = (vh.T / s[None]) @ (u.T @ y)
        norm = float((x @ w - y).norm() / y.norm().clamp_min(1e-12))
        _require(math.isfinite(norm) and finite(w), "unstable learned operator")
        ranks.append(rank)
        conds.append(float(s[0] / s[-1]))
        counts.append(len(x))
        errs.append(norm)
        banks.append(w)
    return Transport(torch.stack(banks), tuple(ranks), tuple(conds), tuple(counts), tuple(errs))


@dataclass(frozen=True)
class Transition:
    gate: torch.Tensor  # [d, channels]
    up: torch.Tensor  # [d, channels]
    out: torch.Tensor  # [channels, output]
    state: torch.Tensor  # train-time readout for attribution
    action: torch.Tensor
    operators: Transport

    @torch.no_grad()
    def project(self, x, *, dtype=None):
        """Pre-normalization output. dtype rounds weights before the float32 probe."""
        _require(
            _matrix(x)
            and x.size(1) == self.gate.size(0)
            and x.device == self.gate.device
            and dtype in (None, torch.float32, torch.float16, torch.bfloat16),
            "incompatible probe",
        )
        g, u, d = (v.to(dtype=dtype or v.dtype).float() for v in (self.gate, self.up, self.out))
        y = (F.silu(x.float() @ g) * (x.float() @ u)) @ d
        _require(finite(y), "probe overflow")
        return y

    @torch.no_grad()
    def components(self, x):
        """Continuous state and action drives. Only for diagnostics outside the model."""
        _require(
            _matrix(x) and x.size(1) == len(self.state) and self.state.device == x.device,
            "invalid hidden states",
        )
        return x.float() @ self.state, x.float() @ self.action

    @torch.no_grad()
    def rows(self, encoder=None, *, scale=1.0, dtype=torch.float32):
        """Return Linear layouts [channels,d], [channels,d], [out,channels]."""
        _require(
            dtype in (torch.float32, torch.float16, torch.bfloat16)
            and math.isfinite(scale)
            and scale > 0,
            "invalid output scale or storage",
        )
        z = self.out
        if encoder is not None:
            _require(
                _matrix(encoder) and encoder.size(0) == z.size(1) and encoder.device == z.device,
                "supply a sensor x residual encoding",
            )
            z = z @ encoder.float()
        rows = tuple(v.T.contiguous().to(dtype).clone() for v in (self.gate, self.up, z * scale))
        _require(all(finite(t) for t in rows), "overflow in stored rows")
        return rows


@torch.no_grad()
def compile_transition(
    states,
    before,
    action,
    after,
    trigger,
    *,
    orthogonal=False,
    ridge=0.01,
    contrast=4.0,
    amplitude=0.025,
    max_rows=2048,
    weight=None,
    rank_floor=1e-6,
):
    """Fit native paired products in O(number of actions * state rank) channels.

    At a sufficiently positive trigger, SiLU(t+z)-SiLU(t-z) is approximately
    2z. Both terms shrink at a sufficiently negative trigger. This is a learned
    soft mixture, not a hard dispatch or guarantee of isolation. Inspect leakage
    in the actual normalized MLP and replay the full held-out data.
    """
    _require(
        _matrix(states)
        and _matrix(before)
        and _matrix(trigger)
        and before.device == states.device == trigger.device
        and len(states) == len(before)
        and trigger.shape == (states.size(1), 1),
        "need hidden states and one compatible trigger",
    )
    _require(
        all(math.isfinite(v) and v > 0 for v in (ridge, contrast, amplitude))
        and type(max_rows) is int
        and max_rows > 0,
        "invalid fit settings",
    )
    _require(
        isinstance(action, torch.Tensor)
        and action.ndim == 1
        and action.dtype == torch.long
        and 2 * before.size(1) * action.unique().numel() <= max_rows,
        "invalid actions or row budget",
    )
    bank = transport(
        before, action, after, orthogonal=orthogonal, weight=weight, rank_floor=rank_floor
    )
    count, rank, _ = bank.maps.shape
    x = states.float()
    y = torch.cat([before.float(), F.one_hot(action, count).float()], 1)
    if weight is not None:
        s = weight.float().sqrt()[:, None]
        x = x * s
        y = y * s
    metric = RidgeMap(x, ridge, borrowed=True, precision=torch.float64)
    fitted = metric.fit(y)
    state = fitted[:, :rank].contiguous()
    act = fitted[:, rank:].contiguous()
    m = contrast * act.repeat_interleave(rank, dim=1)
    g = torch.cat([trigger.float() + m, trigger.float() - m], 1)
    u = amplitude * state.repeat(1, 2 * count)
    d = bank.maps.flatten(0, 1).float() / (2 * contrast * amplitude)
    w = torch.cat([d, -d], 0)
    _require(all(finite(v) for v in (g, u, w)), "nonfinite transition weights")
    return Transition(g, u, w, state, act, bank)


@dataclass(frozen=True)
class Interaction:
    gate: torch.Tensor
    up: torch.Tensor
    out: torch.Tensor
    read: torch.Tensor
    terms: tuple[tuple[int, int], ...]
    condition: float
    residual: float

    project = Transition.project
    rows = Transition.rows

    def record(self):
        return dict(terms=self.terms, condition=self.condition, relative_residual=self.residual)


@torch.no_grad()
def compile_pairs(
    states,
    factors,
    after,
    trigger,
    *,
    ridge=0.01,
    contrast=4.0,
    amplitude=0.025,
    include_linear=False,
    include_constant=False,
    max_rows=2048,
    rank_floor=1e-6,
    readout=None,
):
    """Compile pair interactions between independent signed factors.

    Example factors could encode horizontal position, vertical position and
    motion. No destination formula or action-conditioned routing is given.
    With k factors the pure interaction basis has k(k-1)/2 terms. Index k in
    the returned terms denotes a fitted constant channel. Both readout and
    operator must be evaluated separately on withheld factor combinations.
    """
    _require(
        all(_matrix(x) and x.device == states.device for x in (states, factors, after, trigger))
        and len(factors) == len(states) == len(after)
        and trigger.shape == (states.size(1), 1),
        "expected aligned states, factors and future codes",
    )
    _require(
        all(math.isfinite(x) and x > 0 for x in (ridge, contrast, amplitude, rank_floor))
        and rank_floor < 1
        and all(type(z) is bool for z in (include_constant, include_linear))
        and type(max_rows) is int
        and max_rows > 0,
        "invalid interaction options",
    )
    k = factors.size(1)
    count = k * (k - 1) // 2 + k * int(include_linear) + int(include_constant)
    _require(0 < 2 * count <= max_rows, "empty interaction or row budget exceeded")
    terms = [(i, j) for i in range(k) for j in range(i + 1, k)]
    f = factors.double()
    if include_constant or include_linear:
        f = torch.cat([f, torch.ones_like(f[:, :1])], dim=1)
        if include_linear:
            terms.extend((i, k) for i in range(k))
        if include_constant:
            terms.append((k, k))
    i, j = zip(*terms)
    design = f[:, i] * f[:, j]
    _require(finite(design), "product overflow")
    u, s, vh = torch.linalg.svd(design, full_matrices=False)
    _require(len(s) == count and s[-1] > rank_floor * s[0], "interactions are not identifiable")
    target = after.double()
    coef = (vh.T / s[None]) @ (u.T @ target)
    err = float((design @ coef - target).norm() / target.norm().clamp_min(1e-12))
    cond = float(s[0] / s[-1])
    if readout is None:
        read = RidgeMap(states.float(), ridge, precision=torch.float64, borrowed=True).fit(f)
    else:
        _require(
            _matrix(readout)
            and readout.shape == (states.size(1), f.size(1))
            and readout.device == states.device,
            "supply a fitted feature by factor matrix in the same order",
        )
        read = readout.float().detach().clone()
    high = read[:, i] * contrast
    gate = torch.cat([trigger.float() + high, trigger.float() - high], 1)
    up = read[:, j].repeat(1, 2) * amplitude
    down = torch.cat([coef, -coef], 0).float() / (2 * contrast * amplitude)
    _require(all(finite(v) for v in (gate, up, down)) and math.isfinite(err), "unstable factors")
    return Interaction(gate, up, down, read, tuple(terms), cond, err)
