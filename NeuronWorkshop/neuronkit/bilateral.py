"""Two-sided neural transitions with no square operator on a flattened scene.

Learn L[j] and R[j] from observed pairs, so Y is approximately L[j] X R[j].
Use alternating orthogonal least squares with independent restarts.
The interface fits no location classes and assumes no pixel arrangement.
It assumes a separable spatial and feature transform. A high residual
or poor transfer is evidence against that assumption.

Related ideas include matrix autoregression and group-structured latent
dynamics. Orthogonality is appropriate for reversible motion, not
dissipation or occlusion. Mixtures of orthogonal maps can lose information.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn

from .stateflow import _tensor
from .object_store import require
from .systems import finite


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _rotor(c):
    u, s, v = torch.linalg.svd(c, full_matrices=False)
    # Reflections are allowed. The two signs of a factor pair represent
    # the exact same transformation. No independent sign correction.
    return u @ v, s


def _gram_start(x, y):
    """Recover relative singular bases and synchronize their signs.

    If Y_i = L X_i R exactly with orthogonal L,R, the pooled row and
    feature Gramians transform by conjugation. When their spectra are
    simple the paired eigenvectors agree up to signs. In these coordinates
    correlations are signed energies. For connected support the leading
    singular vectors recover signs up to a global flip. With tied spectra,
    noise or disconnected support this is only a candidate initialization.
    """

    def factors(z):
        n, p, q = z.shape
        a = z.transpose(0, 1).reshape(p, -1)
        b = z.reshape(-1, q)
        l = torch.linalg.eigh(a @ a.T)[1]
        r = torch.linalg.eigh(b.T @ b)[1]
        return r, l.T @ z @ r

    u, a = factors(x)
    v, b = factors(y)
    cross = (a * b).sum(0)
    require(finite(cross), "unbounded pair statistics")
    # Replacing ties with +1 keeps this a full orthogonal candidate.
    # Quality is checked on observations by the same solver as all starts.
    phase = torch.linalg.svd(cross, full_matrices=False).Vh[0]
    sign = 1.0 - 2.0 * (phase < 0.0).to(u)
    return (u * sign) @ v.T


def _attempt(x, y, r, steps, tolerance):
    old = math.inf
    loss = []
    for _ in range(steps):
        # Compress the example and channel indices together. Reductions
        # do not use a square matrix in the flattened scene space.
        n, p, q = x.shape
        a = y.transpose(0, 1).reshape(p, -1)
        b = (x @ r).transpose(0, 1).reshape(p, -1)
        l, left = _rotor(a @ b.T)
        h = l @ x
        r, right = _rotor(h.reshape(-1, q).T @ y.reshape(-1, q))
        delta = h @ r - y
        score = float(delta.square().sum() / y.square().sum())
        require(math.isfinite(score), "nonfinite transition fit")
        loss.append(score)
        if abs(old - score) <= tolerance * max(1.0, old if math.isfinite(old) else 1.0):
            break
        old = score
    return (score, l, r, left, right, loss)


@dataclass(frozen=True)
class Fit:
    left: torch.Tensor
    right: torch.Tensor
    report: dict

    def cell(self):
        return Transition(self.left, self.right)


@torch.no_grad()
def learn(
    previous,
    event,
    subsequent,
    *,
    steps=32,
    restarts=3,
    seed=11173,
    tolerance=1.0e-11,
    relative=1.0e-8,
    storage=torch.float32,
    max_bytes=1024**3,
    gram=True,
):
    """Fit each action separately. Supply [observations,rows,channels].

    Event IDs are zero-based and consecutive. Evaluate held-out scenes,
    longer compositions and noncommuting orders. Neither an optimal global
    fit nor a unique factorization follows from these diagnostics.
    gram=True starts with relative eigenspaces, then identity, then
    random orthogonal starts up to the requested total. gram=False
    uses identity followed by random starts.
    """
    require(
        _tensor(previous, 3)
        and _tensor(subsequent, 3)
        and previous.shape == subsequent.shape
        and previous.device == subsequent.device
        and isinstance(event, torch.Tensor)
        and event.dtype == torch.long
        and event.shape == (len(previous),)
        and event.device == previous.device
        and event.min() == 0
        and int(event.max()) < len(previous)
        and type(seed) is int
        and 0 <= seed <= 2**63 - 1
        and type(max_bytes) is int
        and type(steps) is int
        and 1 <= steps <= 4096
        and type(restarts) is int
        and 1 <= restarts <= 128
        and type(gram) is bool
        and _positive(tolerance)
        and _positive(relative)
        and relative < 1
        and storage in (torch.float32, torch.float64),
        "invalid transition observations or settings",
    )
    n, p, q = previous.shape
    k = int(event.max()) + 1
    counts = event.bincount()
    peak = int(counts.max())
    require(
        counts.min() >= 2 and int(counts.min()) * min(p, q) >= max(p, q),
        "missing or too few event examples",
    )
    estimate = 8 * (10 * peak * p * q + (14 + 4 * k) * (p * p + q * q) + 5 * n)
    require(max_bytes >= estimate, "transition fit exceeds budget")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    left = []
    right = []
    fits = []
    for j in range(k):
        x = previous[event == j].double()
        y = subsequent[event == j].double()
        require(y.norm() > 0 and finite(y.norm()), "zero or unbounded target")
        best = None
        all_trials = []
        for start in range(restarts):
            r = torch.eye(q, device=x.device, dtype=torch.double)
            if start == 0 and gram:
                r = _gram_start(x, y)
            elif start > int(gram):
                r = _rotor(
                    torch.randn((q, q), dtype=torch.double, generator=generator).to(x.device)
                )[0]
            trial = _attempt(x, y, r, steps, tolerance)
            all_trials.append((len(trial[-1]), trial[0]))
            if best is None or trial[0] < best[0]:
                best = trial
        _, l, r, ls, rs, progress = best
        require(
            min(float(ls[0]), float(rs[0])) > 0
            and ls[-1] > ls[0] * relative
            and rs[-1] > rs[0] * relative,
            "singular partial fit, increase support or reduce width",
        )
        a = l.to(storage)
        b = r.to(storage)
        diff = a.double() @ x @ b.double() - y
        quality = (diff.norm() / y.norm()).item()
        require(math.isfinite(quality), "unrepresentable factorization")
        left.append(a)
        right.append(b)
        fits.append(
            dict(
                event=j,
                observations=len(x),
                squared_error=progress,
                relative=quality,
                restart=all_trials,
                condition=[float(ls[0] / ls[-1]), float(rs[0] / rs[-1])],
            )
        )
    result = Fit(
        torch.stack(left),
        torch.stack(right),
        dict(
            shape=[k, p, q],
            gram=gram,
            fit=fits,
            estimate=estimate,
            dense_elements=k * p * p * q * q,
            stored_elements=k * (p * p + q * q),
        ),
    )
    result.cell()
    return result


class Transition(nn.Module):
    """Bounded matrix recurrence. One map per event, no prompt selectors.

    At each time first move the prior state by the weighted event mix,
    assigning unused weight to the identity. Then interpolate toward the
    incoming sensory state, with 'enter' specifying replacement strength.
    The current frame is never acted on by an event from the same step.
    Feed the last result back as 'initial' for streaming.
    """

    def __init__(self, left, right):
        super().__init__()
        require(
            _tensor(left, 3)
            and _tensor(right, 3)
            and len(left) == len(right)
            and all(t.size(1) == t.size(2) for t in (left, right))
            and left.dtype == right.dtype
            and left.dtype in (torch.float32, torch.float64)
            and left.device == right.device,
            "invalid operator geometry",
        )
        for name, v in [("left", left), ("right", right)]:
            s = torch.linalg.svdvals(v.detach().double())
            require((s - 1.0).abs().max() <= 2.0e-6, "need orthogonal transition factors")
            self.register_buffer(name, v.detach().clone().contiguous())
        self.events = nn.Identity()
        self.states = nn.Identity()
        self.eval()

    def dense(self, *, max_bytes=256 * 1024**2):
        """Explicit column-vector matrices on row-major flattened states."""
        size = (
            self.left.element_size()
            * len(self.left)
            * (self.left.size(1) * self.right.size(1)) ** 2
        )
        require(type(max_bytes) is int and max_bytes >= size * 3, "refusing dense transition")
        return torch.stack(
            [torch.kron(l, r.T.contiguous()) for l, r in zip(self.left, self.right, strict=True)]
        )

    def advance(self, state, rate):
        """Apply calibrated event weights [batch,actions] to one batch of states."""
        require(
            isinstance(state, torch.Tensor)
            and state.ndim == 3
            and len(state) > 0
            and state.shape[1:] == (self.left.size(1), self.right.size(1))
            and isinstance(rate, torch.Tensor)
            and rate.shape == (len(state), len(self.left))
            and rate.device == state.device == self.left.device
            and self.left.dtype == state.dtype == rate.dtype
            and state.dtype in (torch.float32, torch.float64),
            "bad event mixture",
        )
        with torch.autocast(state.device.type, enabled=False):
            return self._advance(state, rate)

    def _advance(self, x, rate):
        weight = rate.clamp(0.0, 1.0)
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1.0)
        moved = self.left @ x[:, None] @ self.right
        # Exact identity for no event and exact selected map for one-hot.
        silent = (1.0 - weight.sum(1)).clamp_min(0.0)
        return (moved * weight[:, :, None, None]).sum(1) + x * silent[:, None, None]

    def forward(self, supply, enter, actions, *, initial=None, max_bytes=256 * 1024**2):
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.device == self.left.device
                and v.dtype == self.left.dtype
                for v in (supply, enter, actions)
            )
            and supply.ndim == 4
            and min(supply.shape) > 0
            and enter.shape == (*supply.shape[:2], 1)
            and supply.shape[2:] == (self.left.size(1), self.right.size(1))
            and actions.shape == (*supply.shape[:2], len(self.left))
            and type(max_bytes) is int
            and self.left.dtype in (torch.float32, torch.float64),
            "invalid trajectory geometry",
        )
        require(
            initial is None
            or (
                isinstance(initial, torch.Tensor)
                and initial.shape == supply[:, 0].shape
                and initial.device == supply.device
                and initial.dtype == supply.dtype
            ),
            "bad initial frame",
        )
        # Approximate inference workspace. Excludes training tape, dispatch
        # internals, backend scratch and allocator caching.
        n, t, p, q = supply.shape
        k = actions.size(2)
        work = (
            supply.element_size()
            * n
            * (p * q * (2 * t + 9 + 6 * k) + 4 * t * (k + 1) + k * (p * p + q * q))
        )
        require(max_bytes >= work, "trajectory exceeds budget")
        with torch.autocast(supply.device.type, enabled=False):
            h = torch.zeros_like(supply[:, 0]) if initial is None else initial
            take = enter.clamp(0.0, 1.0)[..., None]
            levels = []
            events = self.events(actions)
            for j in range(t):
                h = torch.lerp(self._advance(h, events[:, j]), supply[:, j], take[:, j])
                levels.append(h)
            return self.states(torch.stack(levels, dim=1))
