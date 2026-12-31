"""Transport a latent vector while a decoder processes new observations.

Learn transition matrices between paired native states. At runtime
all inputs are hidden features, including the continuous strengths of
the events. One controlled affine recurrence handles a whole sequence.
The state exists before a later request and can feed multiple receptors.
No symbolic transition table or answer readout is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

from .object_store import require
from .systems import finite
from .dynamics import transport


def _tensor(x, rank):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == rank
        and min(x.shape) > 0
        and x.is_floating_point()
        and finite(x)
    )


def _positive(a):
    return type(a) in (int, float) and math.isfinite(a) and a > 0


def frame(count, *, device="cpu", dtype=torch.float32):
    """A centered Walsh frame. The arbitrary arrangement has no ordering semantics."""
    require(
        type(count) is int
        and 2 <= count <= 256
        and count & (count - 1) == 0
        and dtype in (torch.float32, torch.float64),
        "need a power of two from 2 through 256",
    )
    v = torch.ones(1, 1, dtype=dtype, device=device)
    while len(v) < count:
        top = torch.cat([v, v], 1)
        v = torch.cat([top, torch.cat([v, -v], 1)])
    return v[:, 1:].contiguous()


def _scan(x):
    # Inclusive products in chronological order. Work linear in time.
    # Compute products at odd indices and recover even ones recursively.
    n = x.size(1)
    if n == 1:
        return x
    pairs = x[:, 0 : n - 1 : 2] @ x[:, 1:n:2]
    odds = _scan(pairs)
    if n == 2:
        return torch.cat([x[:, :1], odds], dim=1)
    evens = torch.cat([x[:, :1], odds[:, : (n - 1) // 2] @ x[:, 2:n:2]], dim=1)
    joint = torch.stack([evens[:, : n // 2], odds], dim=2).flatten(1, 2)
    if n % 2:
        return torch.cat([joint, evens[:, -1:]], dim=1)
    return joint


def scan(matrix, offset, *, initial=None, parallel=True, max_bytes=256 * 1024**2):
    """s[t] = s[t-1] @ matrix[t] + offset[t], batch first, chronological.

    Parallel and serial products can round differently. Budget estimates
    application tensors in inference, excluding allocator, library scratch
    and training tape. Chunk long inputs and supply the final prior state.
    """
    require(
        isinstance(matrix, torch.Tensor)
        and isinstance(offset, torch.Tensor)
        and matrix.ndim == 4
        and min(matrix.shape) > 0
        and matrix.size(-2) == matrix.size(-1)
        and matrix.shape[:-1] == offset.shape
        and matrix.dtype == offset.dtype
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.device == offset.device
        and type(parallel) is bool
        and type(max_bytes) is int,
        "bad transition series or settings",
    )
    n, t, d = offset.shape
    require(
        initial is None
        or (
            isinstance(initial, torch.Tensor)
            and initial.shape == (n, d)
            and initial.device == offset.device
            and initial.dtype == offset.dtype
        ),
        "wrong initial state",
    )
    required = matrix.element_size() * n * t * ((d + 1) ** 2 * 12 if parallel else d * 6)
    require(max_bytes >= required, "state scan exceeds budget")
    with torch.autocast(matrix.device.type, enabled=False):
        y = offset.new_zeros(n, d) if initial is None else initial
        if not parallel:
            levels = []
            for m, z in zip(matrix.unbind(1), offset.unbind(1), strict=True):
                y = torch.bmm(y[:, None, :], m)[:, 0, :] + z
                levels.append(y)
            return torch.stack(levels, dim=1)
        q = torch.cat([F.pad(matrix, (0, 1)), F.pad(offset, (0, 1), value=1.0).unsqueeze(2)], 2)
        prefix = _scan(q)
        if initial is None:
            return prefix[:, :, -1, :d].contiguous().clone()
        return (
            (F.pad(y, (0, 1), value=1.0)[:, None, None, :] @ prefix)[:, :, 0, :d]
            .contiguous()
            .clone()
        )


@dataclass(frozen=True)
class Dynamics:
    operators: torch.Tensor
    report: dict


@torch.no_grad()
def learn(previous, event, subsequent, *, minimum=2, round_tolerance=1.0e-7):
    """Use paired observations only. Try signed permutations when numerically exact.

    Noncommuting and many-step updates are supported. Orthogonality avoids
    radial growth in exact arithmetic. It does not prevent angular drift,
    event errors or collapse under uncertain mixtures. Check long sequences.
    """
    require(
        type(minimum) is int
        and minimum >= 1
        and _positive(round_tolerance)
        and round_tolerance < 0.1,
        "invalid support or rounding tolerance",
    )
    fit = transport(previous, event, subsequent, orthogonal=True)
    require(min(fit.samples) >= minimum, "insufficient observations for a transition")
    a = fit.maps
    rounded = a.round()
    e = rounded.abs()
    exact = (
        ((a - rounded).abs().amax(dim=(1, 2)) <= round_tolerance)
        & (e.sum(1) == 1).all(1)
        & (e.sum(2) == 1).all(1)
    )
    stored = torch.where(exact[:, None, None], rounded, a).float()
    v = stored.double()
    err = (torch.bmm(previous.double()[:, None], v[event])[:, 0] - subsequent.double()).norm(dim=1)
    eye = torch.eye(v.size(-1), device=v.device, dtype=v.dtype)
    drift = (v.transpose(-1, -2) @ v - eye).abs().amax(dim=(1, 2))
    require(finite(err) and finite(drift), "bad learned transitions")
    return Dynamics(
        stored,
        dict(
            fit=fit.record(),
            snapped=exact.tolist(),
            peak_error=float(err.max()),
            average_error=float(err.mean()),
            orthogonality=drift.tolist(),
        ),
    )


class Flow(nn.Module):
    """State updates with convex event weights. Enter replaces the current state.

    supply may be zero at any position. enter in [0,1] controls how
    much is written. actions [B,T,K] are rectified, then divided by
    max(1,sum) so unassigned mass goes to the identity transformation.
    Newly written states are not transformed until a later time.
    """

    def __init__(self, operators):
        super().__init__()
        require(
            _tensor(operators, 3)
            and operators.size(1) == operators.size(2)
            and operators.dtype in (torch.float32, torch.float64),
            "expected square transition matrices",
        )
        # Check singular values before runtime. Invalid mixtures may shrink,
        # but the supplied operators must not be expansive in exact arithmetic.
        largest = torch.linalg.svdvals(operators.detach().double()).max()
        require(float(largest) <= 1.0 + 2.0e-6, "expansive transition")
        self.register_buffer("operators", operators.detach().clone().contiguous())
        self.register_buffer(
            "identity", torch.eye(operators.size(1), device=operators.device, dtype=operators.dtype)
        )
        self.events = nn.Identity()
        self.states = nn.Identity()
        self.eval()

    def forward(
        self, supply, enter, actions, *, initial=None, parallel=True, max_bytes=256 * 1024**2
    ):
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.ndim == 3
                and v.device == self.operators.device
                and v.dtype == self.operators.dtype
                for v in (supply, enter, actions)
            )
            and self.operators.dtype in (torch.float32, torch.float64)
            and enter.shape == supply[..., :1].shape
            and supply.size(2) == len(self.identity)
            and actions.shape == (*supply.shape[:2], len(self.operators))
            and supply.numel()
            and type(max_bytes) is int,
            "unaligned signal or geometry",
        )
        base = supply.element_size() * (
            supply.numel() * (5 * supply.size(-1) + 4) + actions.numel() * 3
        )
        require(max_bytes > base, "transition bank exceeds budget")
        with torch.autocast(supply.device.type, enabled=False):
            incoming = enter.clamp(0.0, 1.0)
            w = self.events(actions).clamp(0.0, 1.0)
            rate = w / w.sum(-1, keepdim=True).clamp_min(1.0)
            op = self.operators - self.identity
            z = F.linear(rate, op.flatten(1).T).unflatten(-1, self.identity.shape)
            matrix = (self.identity + z) * (1.0 - incoming[..., None])
            y = scan(
                matrix,
                supply * incoming,
                initial=initial,
                parallel=parallel,
                max_bytes=max_bytes - base,
            )
            return self.states(y)
