"""Joint bounds on paths through a weight matrix, without flattening products.

For fixed input vectors x and downstream directions q, the drive is
q @ W @ x. One observation can involve many outputs, for example a signed
contrast between two channels or a first-order margin derivative. The
Jacobian row would be q ⊗ x. Its Gram matrix is the elementwise product
of the two ordinary Gram matrices. The large design is never constructed.

Bounds concern these fixed measurements only. Approximate curves and
local derivatives must be followed by unrestricted full-network checks.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .systems import finite
from .graft import _require


def _mat(t):
    return isinstance(t, torch.Tensor) and t.ndim == 2 and t.is_floating_point() and finite(t)


def _eq(v):
    return (id(v), v._version, v.data_ptr(), v.shape, v.stride(), v.device, v.dtype)


@dataclass(frozen=True)
class Proposal:
    original: torch.Tensor
    weight: torch.Tensor | None
    report: dict

    def change(self, model, name):
        """Convert a checked, nonempty edit to Ledger format. Refuse baseline drift."""
        w = model.get_parameter(name)
        u = self.weight
        _require(
            u is not None
            and _mat(u)
            and u.shape == w.shape
            and u.device == w.device == self.original.device
            and u.dtype == w.dtype == self.original.dtype
            and torch.equal(w, self.original),
            "no solution or weight drift",
        )
        ids = (w.flatten() != u.flatten()).nonzero().flatten()
        _require(len(ids) > 0, "empty proposal")
        return {name: (ids.tolist(), u.flatten()[ids].detach().clone())}


class Coupled:
    """Represent many input/output probes, optionally reusing vectors via pairs.

    If pairs is omitted each row of inputs is paired with the corresponding
    row of probes. Otherwise pairs is an [observations,2] long tensor of row
    indices. For all output channels use Coupled.columns. All projections and
    solves use float64. max_bytes covers estimated tensor scratch, excluding
    inputs, model-sized working and result copies, returned projections and
    vendor workspaces. Do not mutate borrowed tensors.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, inputs, probes, *, pairs=None, borrowed=False, max_bytes=512 * 1024**2):
        _require(
            _mat(inputs)
            and _mat(probes)
            and inputs.device == probes.device
            and type(max_bytes) is int
            and max_bytes > 0
            and type(borrowed) is bool,
            "invalid inputs, probes, or budget",
        )
        if pairs is None:
            _require(len(inputs) == len(probes), "unaligned probes")
            n = len(inputs)
        else:
            _require(
                isinstance(pairs, torch.Tensor)
                and pairs.ndim == 2
                and pairs.shape[1] == 2
                and len(pairs) > 0
                and pairs.dtype == torch.long
                and pairs.device == inputs.device
                and pairs.min() >= 0
                and pairs[:, 0].max() < len(inputs)
                and pairs[:, 1].max() < len(probes),
                "invalid probe indices",
            )
            n = len(pairs)
        self.size = n
        self.limit = max_bytes
        self.shape = (probes.size(1), inputs.size(1))
        self.device = inputs.device

        def freeze(t):
            if borrowed:
                _require(not t.is_inference(), "inference tensors require private copies")
                return t.detach()
            return t.detach().clone()

        self.x, self.q = map(freeze, (inputs, probes))
        self.links = None if pairs is None else freeze(pairs)
        self._columns = False
        self._stamp = self._signature()

    @classmethod
    def columns(cls, inputs, outputs, **options):
        """Use all [input,output] pairs in row-major order, with no identity matrix."""
        _require(
            _mat(inputs) and type(outputs) is int and outputs > 0 and options.get("pairs") is None,
            "expected inputs and a positive number of channels",
        )
        obj = cls(inputs, torch.ones(len(inputs), 1, device=inputs.device), **options)
        obj._columns = True
        obj.shape = (outputs, inputs.shape[1])
        obj.size = len(inputs) * outputs
        obj._stamp = obj._signature()
        return obj

    def _signature(self):
        return (
            self.shape,
            self.size,
            self._columns,
            tuple(_eq(t) for t in (self.x, self.q, self.links) if t is not None),
        )

    def _check(self, w):
        _require(self._signature() == self._stamp, "stale or mutated probe system")
        _require(_mat(w) and w.shape == self.shape and w.device == self.device, "invalid weight")

    def _gather(self, i):
        if self._columns:
            return self.x[i // self.shape[0]].double(), torch.nn.functional.one_hot(
                i % self.shape[0], self.shape[0]
            ).double()
        a, b = (i, i) if self.links is None else self.links[i].unbind(1)
        return self.x[a].double(), self.q[b].double()

    @torch.no_grad()
    def project(self, weight):
        self._check(weight)
        n = len(self.x) if self._columns else self.size
        rows = self.limit // (8 * (sum(self.shape) * 4 + 16))
        _require(rows >= 1, "insufficient projection workspace")
        w = weight.double()
        z = torch.empty(
            (n, self.shape[0] if self._columns else 1), device=self.device, dtype=torch.double
        )
        for j in range(0, n, rows):
            if self._columns:
                z[j : j + rows] = self.x[j : j + rows].double() @ w.T
            else:
                x, q = self._gather(torch.arange(j, min(n, j + rows), device=self.device))
                z[j : j + rows] = ((x @ w.T) * q).sum(1, keepdim=True)
        _require(finite(z), "nonfinite projected drive")
        return z if self._columns else z[:, 0]

    def _bounds(self, y, low, high):
        def spread(v):
            t = torch.as_tensor(v, device=self.device, dtype=torch.double)
            _require(t.shape in ((), y.shape), "bounds need one value per probe")
            return t.expand_as(y).reshape(-1)

        a, b = map(spread, (low, high))
        _require(((a <= b) & (a < torch.inf) & (b > -torch.inf)).all(), "bad bounds")
        return a, b

    def _capacity(self, n):
        # A small active Gram plus gathers and solve vectors.
        return (6 * n * n + 6 * n * (sum(self.shape) + 8) + 18 * self.size) * 8

    @torch.no_grad()
    def solve(
        self,
        weight,
        lower,
        upper,
        *,
        tolerance=0.0,
        clearance=0.0,
        radius=None,
        passes=16,
        max_active=512,
        add_rows=48,
        iterations=300,
    ):
        """Least movement via active constraints and a signed dual iteration.

        A success is rechecked from the proposed stored matrix on every input.
        A failed attempt gives diagnostics, never an infeasibility proof or
        a partial checkpoint. tolerance is an explicit numerical allowance.
        clearance requests an inset for the activated constraints only.
        """
        self._check(weight)
        _require(
            all(type(v) is int and v > 0 for v in (passes, max_active, add_rows, iterations))
            and all(
                type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in (tolerance, clearance) + (() if radius is None else (radius,))
            ),
            "invalid settings",
        )
        _require(self._capacity(1) <= self.limit, "insufficient solver workspace")
        w = weight.detach().clone()
        y = self.project(w)
        lo, hi = self._bounds(y, lower, upper)
        start = y.reshape(-1)
        observed = start
        origin = w.double()
        trial = w
        selected = torch.zeros(self.size, device=self.device, dtype=torch.bool)
        ids = torch.empty(0, device=self.device, dtype=torch.long)
        z = start.new_zeros(0)
        status = "unresolved"
        steps = []

        def finish(reason, value=None):
            return Proposal(
                w,
                value,
                dict(
                    status=reason,
                    trace=steps,
                    active=ids.tolist(),
                    observations=self.size,
                    channels=w.size(0),
                    features=w.size(1),
                    explicit_design_elements=self.size * w.numel(),
                    gram_elements=len(ids) ** 2,
                    tolerance=tolerance,
                ),
            )

        for outer in range(passes + 1):
            excess = torch.maximum(lo - observed, observed - hi).clamp_min_(0.0)
            delta = float((trial.double() - origin).norm())
            _require(finite(excess) and math.isfinite(delta), "drive or movement overflow")
            bad = excess > tolerance
            steps.append(
                dict(
                    misses=int(bad.sum()),
                    max_violation=float(excess.max()),
                    movement=delta,
                    active=len(ids),
                )
            )
            if not bad.any() and (radius is None or delta <= radius):
                return finish("accepted", trial.clone())
            if outer == passes:
                break
            count = min(add_rows, max_active - len(ids), int((bad & ~selected).sum()))
            if count > 0:
                _require(
                    self._capacity(count + len(ids)) <= self.limit, "active Gram exceeds workspace"
                )
                new = excess.masked_fill(selected, -1.0).topk(count).indices
                ids = torch.cat([ids, new])
                selected[new] = True
                z = torch.cat([z, z.new_zeros(count)])
                x, q = self._gather(ids)
                norm = x.norm(dim=1) * q.norm(dim=1)
                if (norm == 0).any():
                    return finish("zero_response")
                _require(finite(norm), "probe scaling overflow")
                a = (lo[ids] - start[ids]) / norm
                b = (hi[ids] - start[ids]) / norm
                inset = torch.minimum((b - a) * 0.5, clearance / norm)
                lower = a + inset
                upper = b - inset
                gram = ((x @ x.T) * (q @ q.T)) / norm[:, None] / norm[None, :]
                _require(finite(gram), "unstable active Gram")
            if not len(ids):
                break
            from .dual import solve as solve_dual

            z, _ = solve_dual(
                gram, lower, upper, warm=z, iterations=iterations, max_bytes=self.limit
            )
            _require(finite(z), "dual overflow")
            updated = (origin + (q.T * (z / norm)) @ x).to(weight)
            if not finite(updated):
                return finish("storage_overflow")
            if not count and torch.equal(trial, updated):
                return finish("active_limit" if len(ids) == max_active else "stalled")
            trial = updated
            observed = self.project(trial).reshape(-1)
        return finish(status)
