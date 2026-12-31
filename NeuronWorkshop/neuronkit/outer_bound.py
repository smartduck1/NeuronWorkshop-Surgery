"""Active-set edits from rank-one response derivatives.

Each observation specifies two vectors u and v and interval bounds on
u @ change @ v. This includes gradients of a linear layer used at exactly
one time step. Intersect the constraints in the space orthogonal to
protected input and output spans. Never expand the [cases,out,in] stack.
The Gram matrix of the active derivatives is the elementwise product of
the two much smaller Gram matrices. A new candidate is checked on all
observations after factor storage.

Linear acceptance alone says nothing about nonlinear replies or combined
base-weight rounding. Verify the actual merged artifact on fresh inputs.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .stateflow import _tensor
from .systems import finite
from .dual import solve


def _span(basis, d, device):
    if basis is None:
        return None
    require(
        _tensor(basis, 2) and basis.device == device and basis.size(1) == d and len(basis) <= d,
        "invalid protected directions",
    )
    q = basis.double()
    err = q @ q.T
    err.diagonal().sub_(1.0)
    require(
        finite(err) and float(err.abs().max()) <= 2.0e-6,
        "normalize each protected basis before fitting",
    )
    return torch.linalg.qr(q.T, mode="reduced").Q.T


def _remove(rows, basis):
    x = rows.double()
    if basis is None:
        return x
    return x - (x @ basis.T) @ basis


@dataclass(frozen=True)
class Update:
    left: torch.Tensor
    right: torch.Tensor
    support: torch.Tensor
    response: torch.Tensor
    report: dict

    def merged(self, base, *, max_bytes=512 * 1024**2):
        """Materialize in base dtype. Recheck any cap on the stored change."""
        require(
            _tensor(base, 2)
            and base.shape == (self.left.size(1), self.right.size(1))
            and base.device == self.left.device
            and type(max_bytes) is int
            and max_bytes >= 8 * (4 * base.numel() + self.left.numel() + self.right.numel()),
            "bad matrix or merge budget",
        )
        out = (base.double() + self.left.double().T @ self.right.double()).to(base)
        require(finite(out), "nonfinite merged matrix")
        return out


def _limits(z, n, device):
    y = torch.as_tensor(z, dtype=torch.float64, device=device)
    require(y.ndim == 0 or y.shape == (n,), "bad limit shape")
    return y.expand(n)


def _read(a, b, l, r):
    return ((a @ l.T) * (b @ r.T)).sum(1)


def _budget(n, d, c, k, extra):
    return 8 * (5 * n * (d + c) + 18 * n + 4 * n * k + 12 * k * (d + c) + 32 * k * k + extra)


@torch.no_grad()
def fit(
    output,
    source,
    lower,
    upper=math.inf,
    *,
    keep_output=None,
    keep_source=None,
    radius=None,
    storage=torch.float32,
    clearance=0.0,
    tolerance=1.0e-7,
    leak=1.0e-6,
    active=128,
    add=12,
    passes=16,
    iterations=512,
    max_bytes=512 * 1024**2,
):
    """Fit a compact update. Protections contain orthonormal *rows*.

    lower and upper refer to desired changes, not absolute scores.
    radius bounds the Frobenius norm of the stored factors' product.
    leak bounds the norm mapping protected inputs or arriving in protected
    output directions. An unresolved result is not proof of infeasibility.
    """
    require(
        _tensor(output, 2)
        and _tensor(source, 2)
        and output.device == source.device
        and len(output) == len(source)
        and all(type(x) is int and x > 0 for x in (active, add, passes, iterations, max_bytes))
        and storage in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and (
            radius is None or type(radius) in (int, float) and math.isfinite(radius) and radius > 0
        )
        and all(
            type(x) in (int, float) and math.isfinite(x) and x >= 0
            for x in (clearance, tolerance, leak)
        ),
        "invalid interval edit data or search settings",
    )
    n, d = output.shape
    c = source.size(1)
    k = min(n, active)
    extra = sum(8 * t.numel() for t in (keep_output, keep_source) if isinstance(t, torch.Tensor))
    estimate = _budget(n, d, c, k, extra)
    require(max_bytes >= estimate, "factored edit exceeds working budget")
    left = _span(keep_output, d, output.device)
    right = _span(keep_source, c, source.device)
    a = _remove(output, left)
    b = _remove(source, right)
    lo = _limits(lower, n, a.device)
    hi = _limits(upper, n, a.device)
    wanted = lo + clearance
    fence = hi - clearance
    require(
        (lo <= hi).all()
        and (lo < math.inf).all()
        and (hi > -math.inf).all()
        and (wanted <= fence).all()
        and (wanted < math.inf).all()
        and (fence > -math.inf).all(),
        "invalid or collapsed response interval",
    )
    norms = a.norm(dim=1) * b.norm(dim=1)
    require(finite(norms) and finite(a) and finite(b), "derivative overflow")
    safe = norms > 0.0
    indices = torch.empty(0, device=a.device, dtype=torch.long)
    u = a.new_empty((0, d), dtype=storage)
    v = b.new_empty((0, c), dtype=storage)
    support = indices
    history = []
    measured = a.new_zeros(n)
    status = "unresolved"
    for step in range(passes + 1):
        l = u.double()
        r = v.double()
        g = l @ l.T
        h = r @ r.T
        error = (g * h).sum()
        # The compact product can contain cancelling terms. Check the norm
        # using both QR factors instead of a near-zero difference of energies.
        if len(l):
            ql = torch.linalg.qr(l.T, mode="r").R
            qr = torch.linalg.qr(r.T, mode="r").R
            size = float((ql @ qr.T).norm())
            leak_l = 0.0 if left is None else float(((left @ l.T) @ qr.T).norm())
            leak_r = 0.0 if right is None else float(((right @ r.T) @ ql.T).norm())
        else:
            size = leak_l = leak_r = 0.0
        require(
            math.isfinite(size)
            and math.isfinite(leak_l)
            and math.isfinite(leak_r)
            and finite(error),
            "nonfinite step",
        )
        measured = _read(output.double(), source.double(), l, r)
        excess = torch.maximum(lo - measured, measured - hi).clamp_min(0.0)
        require(finite(measured) and finite(excess), "unrepresentable response")
        worst = float(excess.max())
        missing = int((excess > tolerance).sum())
        row = dict(
            terms=len(l),
            active=len(indices),
            worst=worst,
            violations=missing,
            movement=size,
            output_leak=leak_l,
            input_leak=leak_r,
        )
        history.append(row)
        if not missing:
            status = (
                "verified"
                if (radius is None or size <= radius) and max(leak_l, leak_r) <= leak
                else "budget"
            )
            break
        if not step and bool(((~safe) & (excess > tolerance)).any()):
            status = "silent"
            break
        if step >= passes or len(indices) >= k:
            break
        amount = torch.maximum(wanted - measured, measured - fence)
        ranking = amount / norms.masked_fill(~safe, 1.0)
        ranking[~safe] = -math.inf
        ranking[indices] = -math.inf
        picked = ranking.topk(min(add, k - len(indices))).indices
        picked = picked[ranking[picked] > 0.0]
        if not len(picked):
            break
        indices = torch.cat([indices, picked])
        scale = norms[indices]
        x = a[indices] / a[indices].norm(dim=1, keepdim=True)
        y = b[indices] / b[indices].norm(dim=1, keepdim=True)
        gram = (x @ x.T) * (y @ y.T)
        dual, stats = solve(
            gram,
            wanted[indices] / scale,
            fence[indices] / scale,
            iterations=iterations,
            max_bytes=max_bytes,
        )
        row["solver"] = stats
        keep = dual != 0.0
        support = indices[keep]
        z = dual[keep]
        root = z.abs().sqrt()
        u = (x[keep] * (root * z.sign())[:, None]).to(storage)
        v = (y[keep] * root[:, None]).to(storage)
        require(finite(u) and finite(v), "nonfinite stored factors")
    report = dict(
        status=status,
        rows=n,
        depth=d,
        width=c,
        terms=len(u),
        movement=size,
        violations=missing,
        worst=worst,
        input_leak=leak_r,
        output_leak=leak_l,
        estimated_bytes=estimate,
        history=history,
    )
    return Update(u, v, support, measured, report)
