"""Plan a local rotation from many competing first-order requirements.

Use output[q] as the derivative of a protected margin with respect to
a linear output, source[q] as the input on the selected columns, and
lower[q], upper[q] as bounds on the desired *change*. Repeated examples
can specify different metrics. The tangent is normal to every column.
Try exact continuous turns, round to original precision, then recheck the
stored displacement. A predicted pass never replaces model validation.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite
from . import bounds, fixed_arc, outer_bound


def _limits(bound, reference):
    x = torch.as_tensor(bound, device=reference.device, dtype=torch.float64)
    require(x.ndim == 0 or x.shape == (len(reference),), "need one bound per observation")
    return x.expand(len(reference))


def _fields(matrix, index, output, source, max_bytes):
    require(
        all(
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and x.is_floating_point()
            and x.layout == torch.strided
            and not x.is_meta
            and x.numel() > 0
            and x.device == matrix.device
            for x in (matrix, output, source)
        )
        and isinstance(index, torch.Tensor)
        and index.ndim == 1
        and index.dtype == torch.long
        and index.device == matrix.device
        and index.layout == torch.strided
        and len(output) == len(source)
        and output.size(1) == len(matrix)
        and source.size(1) == len(index)
        and type(max_bytes) is int
        and max_bytes > 0,
        "need D by N matrix, selected indices, and aligned output/source vectors",
    )
    size = 8 * (10 * matrix.numel() + 12 * (output.numel() + source.numel()) + 80 * len(output))
    require(
        size <= max_bytes and finite(output) and finite(source),
        "invalid data or excessive workspace",
    )
    return size


def _response(output, source, delta):
    return ((output.double() @ delta.double()) * source.double()).sum(1)


@dataclass(frozen=True)
class Trial:
    weight: torch.Tensor
    response: torch.Tensor
    passed: torch.Tensor
    report: dict


@dataclass(frozen=True)
class Plan:
    geometry: fixed_arc.Basis
    path: fixed_arc.Arc | None
    output: torch.Tensor
    source: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    radius: float | None
    tolerance: float
    stamp: tuple
    report: dict

    @torch.no_grad()
    def trial(self, amount=1.0, *, max_bytes=512 * 1024**2):
        """Compute a stored proposal. Inspect prediction, cap and geometry separately."""
        frame = self.geometry
        w, idx = frame.origin, frame.index
        a, b = self.output, self.source
        require(
            self.stamp == tuple(q._version for q in (w, idx, a, b, self.lower, self.upper))
            and type(amount) in (int, float)
            and math.isfinite(amount),
            "changed problem or invalid travel",
        )
        cost = _fields(w, idx, a, b, max_bytes)
        if self.path is None:
            value = w.clone()
            movement = dict(touched=0, relative=0.0, ideal_gram=0.0, stored_gram=0.0)
        else:
            rotated = self.path.turn(amount, max_bytes=max_bytes - cost)
            value = rotated.matrix
            movement = rotated.report
        delta = value[:, idx].double() - w[:, idx].double()
        score = _response(a, b, delta)
        require(finite(score), "nonfinite predicted change")
        ok = (score >= self.lower - self.tolerance) & (score <= self.upper + self.tolerance)
        length = float(delta.norm())
        require(math.isfinite(length), "overflow in displacement")
        within = self.radius is None or length <= self.radius
        return Trial(
            value,
            score,
            ok,
            dict(
                geometry=movement,
                radius=self.radius,
                length=length,
                violations=int((~ok).sum()),
                within=within,
                predicted=bool(ok.all()) and within,
            ),
        )


@torch.no_grad()
def fit(
    matrix,
    index,
    output,
    source,
    lower,
    upper=math.inf,
    *,
    method="auto",
    clearance=1.0e-5,
    tolerance=1.0e-6,
    radius=None,
    active=512,
    add=48,
    passes=48,
    iterations=None,
    max_bytes=512 * 1024**2,
):
    """Separate single-source rows; use a factored joint system for coactivity.

    Choose auto, separate or joint. Separate is valid only when each
    constraint sees at most one selected channel. Clearance is in units
    of movement along a normalized derivative. Tolerance is checked again
    in actual response units during trial(). A failed proposal is still
    inspectable but does not certify infeasibility. With iterations=None,
    retry an unresolved joint problem at 6144 iterations after the shorter
    768-iteration search. Explicit limits disable retries. No parameter is changed.
    """
    cost = _fields(matrix, index, output, source, max_bytes)
    require(
        method in ("auto", "joint", "separate")
        and all(
            type(q) in (int, float) and math.isfinite(q) and q >= 0.0
            for q in (clearance, tolerance)
        )
        and (
            radius is None
            or type(radius) in (int, float)
            and math.isfinite(radius)
            and radius > 0.0
        )
        and all(type(q) is int and q > 0 for q in (active, add, passes))
        and (iterations is None or type(iterations) is int and iterations > 0)
        and 8 * (16 * active * active + 16 * active * output.size(1)) <= max_bytes - cost,
        "invalid or excessive solver settings",
    )
    with torch.inference_mode(False):
        frame = fixed_arc.frame(matrix, index, max_bytes=max_bytes - cost)
        lo = _limits(lower, output).clone()
        hi = _limits(upper, output).clone()
        require(
            bool(((lo <= hi) & (lo < math.inf) & (hi > -math.inf)).all()), "bad response limits"
        )
        a = output.detach().clone()
        b = source.detach().clone()
        w = frame.origin
        idx = frame.index
        movable = frame.normal(a.T, max_bytes=max_bytes - cost).T
        exclusive = bool((b.count_nonzero(dim=1) <= 1).all())
        if method == "auto":
            method = "separate" if exclusive else "joint"
        require(method != "separate" or exclusive, "coactive sources require joint fitting")
        zero_ok = (lo <= tolerance) & (hi >= -tolerance)
        scale = movable.norm(dim=1) * b.double().norm(dim=1)
        require(finite(scale), "nonfinite derivative norm")
        live = scale > 0.0
        silent = ~live & ~zero_ok
        fields = []
        velocities = w.new_zeros((len(w), len(idx)), dtype=torch.float64)
        common = dict(passes=passes, iterations=768 if iterations is None else iterations)
        if method == "separate":
            for j in range(len(idx)):
                sel = live & (b[:, j] != 0.0)
                if not bool(sel.any()) or bool(zero_ok[sel].all()):
                    continue
                rows = movable[sel] * b[sel, j, None].double()
                length = rows.norm(dim=1)
                require(
                    bool((length > 0.0).all()) and finite(length),
                    "unrepresentable directional norm",
                )
                result = bounds.repair(
                    w.new_zeros(len(w), dtype=torch.float64),
                    rows / length[:, None],
                    lo[sel] / length,
                    hi[sel] / length,
                    clearance=clearance,
                    max_active=active,
                    add_rows=add,
                    tolerance=tolerance,
                    **common,
                )
                fields.append(dict(column=int(idx[j]), solver=result.report))
                if result.weight is not None:
                    velocities[:, j] = result.weight
        elif bool(live.any()) and not bool(zero_ok[live].all()):
            # Normalize factors separately to keep the Gram products finite.
            u = movable[live]
            v = b[live].double()
            attempts = []
            for limit in (768, 6144) if iterations is None else (iterations,):
                result = outer_bound.fit(
                    u / u.norm(dim=1, keepdim=True),
                    v / v.norm(dim=1, keepdim=True),
                    lo[live] / scale[live],
                    hi[live] / scale[live],
                    storage=torch.float64,
                    active=active,
                    add=add,
                    tolerance=tolerance,
                    clearance=clearance,
                    max_bytes=max_bytes - cost,
                    passes=passes,
                    iterations=limit,
                )
                attempts.append(
                    dict(
                        iterations=limit,
                        status=result.report["status"],
                        violations=result.report["violations"],
                    )
                )
                if result.report["status"] != "unresolved":
                    break
            fields.append(dict(solver=result.report, attempts=attempts))
            if result.report["status"] == "verified":
                velocities = result.left.T @ result.right
        speed = velocities.norm(dim=0)
        selected = speed > 0.0
        arc = None
        if bool(selected.any()):
            if bool(selected.all()):
                arc = frame.route(velocities, max_bytes=max_bytes - cost)
            else:
                free = fixed_arc.frame(w, idx[selected], max_bytes=max_bytes - cost)
                arc = free.route(velocities[:, selected], max_bytes=max_bytes - cost)
        predicted = _response(a, b, velocities)
        require(finite(predicted), "overflow in linear response")
        ok = (predicted >= lo - tolerance) & (predicted <= hi + tolerance)
        return Plan(
            frame,
            arc,
            a,
            b,
            lo,
            hi,
            radius,
            tolerance,
            tuple(v._version for v in (w, idx, a, b, lo, hi)),
            dict(
                method=method,
                constraints=len(a),
                active_indices=idx[selected].tolist(),
                silent_conflicts=int(silent.sum()),
                tangent_violations=int((~ok).sum()),
                tangent_norm=float(velocities.norm()),
                solves=fields,
            ),
        )
