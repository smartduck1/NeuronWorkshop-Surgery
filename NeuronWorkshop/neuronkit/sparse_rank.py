"""Generate both binding comparisons and individual weight coordinates.

A small linear program chooses signed changes to selected weights. Its
dual prices all remaining connections via one matrix product. The product
uses inputs and channel sensitivities, never a [cases,classes,weights]
Jacobian. Re-score every rounded proposal against the complete supplied
panel and add new binding rivals. This is an L1 search, not a minimum
cardinality certificate. Calibration only. Always re-run the host.
"""

from __future__ import annotations

import math
import torch

from .coupled import Proposal
from .object_store import require
from .ranking import _accept, _expand, _anchor, _matrix
from .systems import finite
from .wire_search import _inward, _TYPES


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _master(table, goal, objective, penalty):
    """Constrained L1 changes +/- in units of the coordinate cap."""
    import numpy as np

    try:
        from scipy.optimize import linprog
    except ImportError as e:
        raise ImportError("sparse_rank needs SciPy with HiGHS support") from e
    m, p = table.shape
    cost = np.r_[objective, objective, np.full(m, penalty)]
    # table @ (pos-neg) + slack >= goal
    constraints = np.hstack((-table, table, -np.eye(m)))
    result = linprog(
        cost,
        A_ub=constraints,
        b_ub=-goal,
        bounds=[(0.0, 1.0)] * (2 * p) + [(0.0, None)] * m,
        method="highs-ds",
        options=dict(primal_feasibility_tolerance=1e-8, dual_feasibility_tolerance=1e-8),
    )
    if not result.success:
        return None, dict(status=int(result.status), variables=p)
    dual = -result.ineqlin.marginals
    v = result.x[:p] - result.x[p : p + p]
    error = float(np.maximum(goal - table @ v, 0.0).max())
    require(
        np.isfinite(v).all() and np.isfinite(dual).all() and math.isfinite(error),
        "nonfinite pricing solution",
    )
    return (v, dual), dict(status=0, variables=p, slack=error, objective=float(result.fun))


def _choose(X, Q, rhs, cost, allow, pool, cap, columns, grow, rounds, penalty):
    """Price inactive coefficients without constructing a wide constraint matrix."""
    size, dim = X.shape
    unit = (Q.abs().amax(1) * X.abs().amax(1)) * cap
    zero = unit == 0
    if (zero & (rhs > 0)).any():
        return (
            None,
            pool,
            dict(
                status="no local sensitivity", constraints=torch.where(zero & (rhs > 0))[0].tolist()
            ),
        )
    scale = torch.where(zero, 1.0, unit)
    B = Q * (cap / scale[:, None])
    goal = rhs / scale
    require(finite(B) and finite(goal), "unstable normalization")
    goal_np = goal.detach().cpu().numpy()
    best = None
    trail = []
    for j in range(rounds):
        if len(pool):
            left = B[:, pool // dim]
            right = X[:, pool % dim]
            table = (left * right).cpu().numpy()
            trial, row = _master(table, goal_np, cost.flatten()[pool].cpu().numpy(), penalty)
            trail.append(row)
            if trial is None:
                break
            values, dual = trial
            if row["slack"] <= 1.0e-7:
                vec = torch.as_tensor(values, dtype=X.dtype, device=X.device)
                result = X.new_zeros(cost.shape)
                result.flatten()[pool] = vec * cap
                best = result
            dual = torch.as_tensor(dual, dtype=X.dtype, device=X.device)
        else:
            # All slack at the empty solution. A valid initial dual assigns
            # the penalty to positive deficits and zero to all others.
            dual = (goal > 0).to(X) * penalty
        price = (B.T @ (X * dual[:, None])).abs() / cost
        require(finite(price), "nonfinite column prices")
        price.masked_fill_(~allow, 0.0)
        flat = price.flatten()
        flat[pool] = 0
        top = float(flat.max())
        if len(pool):
            trail[-1]["largest_unused"] = top
        count = min(columns - len(pool), grow, int((price > 1.0 + 1.0e-7).sum()))
        if count <= 0 or j + 1 == rounds:
            break
        ix = flat.topk(count).indices
        pool = torch.cat((pool, ix))
    return (
        best,
        pool,
        dict(status="feasible" if best is not None else "restricted solve", pricing=trail),
    )


@torch.no_grad()
def repair(
    states,
    weight,
    accepted,
    margin,
    *,
    cap,
    initial=None,
    transport=None,
    allowed=None,
    cost=None,
    verify=None,
    clearance=0.01,
    penalty=10000.0,
    passes=16,
    comparisons=192,
    add=32,
    columns=512,
    grow=32,
    pricing=12,
    max_changes=None,
    max_bytes=512 * 1024**2,
):
    """Search sparse changes to a stored linear layer or internal projection.

    With no transport, scores are initial + states @ (new-old).T.
    Otherwise multiply each output change by transport [classes,channels]
    or [rows,classes,channels] before adding it to initial. Use a local
    Jacobian through a normalized layer, including any fixed gate scale.
    Optional verify(weight) returns full-panel scores for the *stored*
    matrix. It should be deterministic, read-only and agree with initial
    on the original matrix. Corrections are local. No global impossibility
    follows from a failure. Fixed classes can use zero transport rows.

    cap bounds the absolute change of each coordinate. allowed is a bool
    mask, cost is a positive L1 penalty per coordinate. Both match weight.
    max_changes caps actual nonzero stored changes, not the solver pool.
    The algorithm enforces an explicit minimum margin on every supplied
    row. For multiple accepted choices verification uses the best valid
    one. The most competitive initially valid choice anchors the LP.

    max_bytes estimates explicit tensors and dense solver inputs, excluding
    caller data, callback cost and internal SciPy/BLAS workspace. SciPy is
    optional until a violated comparison requires a solve. Never pass
    held-out targets into this search.
    """
    x, w = states, weight
    require(
        _matrix(x)
        and _matrix(w)
        and w.dtype in _TYPES
        and w.size(1) == x.size(1)
        and x.device == w.device
        and _positive(cap)
        and _positive(penalty)
        and type(clearance) in (float, int)
        and math.isfinite(clearance)
        and clearance >= 0
        and all(
            type(z) is int and z > 0
            for z in (passes, comparisons, add, columns, grow, pricing, max_bytes)
        )
        and pricing >= 2
        and (verify is None or callable(verify))
        and (max_changes is None or (type(max_changes) is int and max_changes >= 0)),
        "invalid sparse search inputs",
    )
    n, d = x.shape
    h = len(w)
    device = x.device
    if transport is not None:
        require(
            isinstance(transport, torch.Tensor)
            and transport.ndim in (2, 3)
            and transport.size(-1) == h
            and (transport.ndim == 2 or len(transport) == n)
            and transport.is_floating_point()
            and transport.device == device
            and finite(transport),
            "bad response map",
        )
        c = transport.size(-2)
    else:
        c = h
    require(c >= 2, "need competing output scores")
    m = min(comparisons, n * (c - 1))
    cols = min(columns, h * d)
    estimate = 8 * (
        n * (d + 11 * c + 3 * h)
        + 22 * h * d
        + 5 * m * (d + h + c)
        + m * (12 * cols + 7 * m + 64)
        + (0 if transport is None else transport.numel())
    )
    require(estimate <= max_bytes, "sparse solve over budget")
    allowed = torch.ones_like(w, dtype=torch.bool) if allowed is None else allowed
    require(
        isinstance(allowed, torch.Tensor)
        and allowed.shape == w.shape
        and allowed.device == device
        and allowed.dtype == torch.bool,
        "bad coordinate permissions",
    )
    if cost is None:
        cost = torch.ones_like(w, dtype=torch.double)
    require(
        _matrix(cost) and cost.shape == w.shape and cost.device == device and cost.min() > 0,
        "invalid coordinate cost",
    )
    cost = cost.double().contiguous()
    maximum = torch.finfo(w.dtype).max
    original = w.detach().contiguous().clone()
    base = original.double()
    low = _inward((base - cap).clamp_min(-maximum), w.dtype, True)
    high = _inward((base + cap).clamp_max(maximum), w.dtype, False)

    # Addition of the radius to a large weight can round outward.
    def retreat(value):
        return torch.where(
            (value - base).abs() > cap, torch.nextafter(value.to(w.dtype), original).double(), value
        )

    low, high = retreat(low), retreat(high)
    allow = allowed & (low < high)
    u = x.double()
    downstream = None if transport is None else transport.double()

    def project(change):
        y = u @ change.T
        if downstream is None:
            return y
        if downstream.ndim == 2:
            return y @ downstream.T
        return torch.bmm(downstream, y[:, :, None]).squeeze(2)

    def valid(t):
        require(_matrix(t) and t.shape == (n, c) and t.device == device, "bad score response")
        return t.double()

    init = valid(project(base) if initial is None else initial)

    def checked(v):
        if verify is None:
            return valid(init + project(v.double() - base))
        trial = v.clone()
        out = valid(verify(trial))
        require(torch.equal(trial, v), "callback modified weight")
        return out

    if verify is not None:
        require(
            torch.equal(checked(original), init), "initial scores differ from the recorded callback"
        )
    goal = _accept(accepted, init)
    anchor = _anchor(init, goal).flatten()
    target = _expand(margin, n, u)
    require(target.min() > 0, "margins must be positive")
    pool = torch.empty(0, dtype=torch.long, device=device)
    constraints = {}
    steps = []
    candidate = original
    scores = init
    solved = None

    def finish(status, result=None):
        return Proposal(
            original,
            result,
            dict(
                status=status,
                rows=n,
                channels=h,
                features=d,
                classes=c,
                solver="priced L1",
                estimate=estimate,
                allowed=int(allow.sum()),
                pool=len(pool),
                stored_changes=int((candidate != original).sum()),
                verified=verify is not None,
                required_replay=True,
                unresolved=bad.nonzero().flatten().tolist(),
                trace=steps,
                constraints=[
                    dict(row=k // c, rival=k % c, demand=v) for k, v in constraints.items()
                ],
            ),
        )

    for turn in range(passes + 1):
        rival = scores.masked_fill(goal, -torch.inf)
        best = scores.masked_fill(~goal, -torch.inf).amax(1)
        gaps = best - rival.amax(1)
        failures = target - gaps
        bad = failures > 0
        delta = candidate.double() - base
        nz = candidate != original
        require(
            finite(gaps)
            and finite(failures)
            and (delta.abs() <= cap).all()
            and not (nz & ~allow).any(),
            "illegal stored update",
        )
        record = dict(
            step=turn,
            misses=int(bad.sum()),
            min_gap=float(gaps.min()),
            worst=float(failures.clamp_min(0.0).max()),
            constraints=len(constraints),
            changed=int(nz.sum()),
            max_change=float(delta.abs().max()),
            l1=float((delta.abs() * cost).sum()),
            solver=solved,
        )
        steps.append(record)
        if not bad.any():
            if max_changes is not None and int(nz.sum()) > max_changes:
                return finish("support limit")
            return finish("accepted", candidate.clone())
        if turn == passes:
            return finish("unresolved")
        if not allow.any():
            return finish("no editable weights")
        # Only the strongest rival per failed example enters in a pass.
        # A newly exposed runner-up can enter the next pass.
        rows = failures.topk(min(add, int(bad.sum()))).indices
        fixed = anchor[rows]
        right = rival[rows].argmax(1)
        gap = scores[rows, fixed] - scores[rows, right]
        predicted = project(delta) if verify is not None else scores - init
        required = predicted[rows, fixed] - predicted[rows, right] + target[rows] - gap + clearance
        require(finite(required), "unstable right-hand side")
        count = 0
        for key, v in zip((rows * c + right).tolist(), required.tolist(), strict=True):
            if len(constraints) < m or key in constraints:
                constraints[key] = max(constraints.get(key, -math.inf), v)
                count += 1
        if not count:
            return finish("constraint limit")
        pairs = torch.tensor(list(constraints), device=device, dtype=torch.long)
        rhs = u.new_tensor(list(constraints.values()))
        i = pairs // c
        right = pairs % c
        left = anchor[i]
        if downstream is None:
            Q = u.new_zeros(len(i), h)
            Q.scatter_(1, left[:, None], 1.0)
            Q.scatter_(1, right[:, None], -1.0)
        elif downstream.ndim == 2:
            Q = downstream[left] - downstream[right]
        else:
            Q = downstream[i, left] - downstream[i, right]
        proposal, pool, solved = _choose(
            u[i], Q, rhs, cost, allow, pool, cap, cols, grow, pricing, penalty
        )
        if proposal is None:
            record["blocked"] = solved
            return finish(solved["status"])
        desired = (base + proposal).to(w.dtype).double().clamp(min=low, max=high)
        candidate = desired.to(w.dtype)
        scores = checked(candidate)
    raise AssertionError("missing stopping condition")


@torch.no_grad()
def reweight(
    states,
    weight,
    accepted,
    margin,
    *,
    cap,
    cycles=4,
    epsilon=0.025,
    cost=None,
    max_changes=None,
    radius=None,
    **settings,
):
    """Prefer earlier active coordinates and keep the smallest passing support.

    Re-solve each cycle from the unchanged original weight. The penalty
    is scaled by 1/(1+abs(previous change)/(cap*epsilon)). Never assume an
    old support stays feasible. Every successful trial passes the entire
    calibration verifier and the same per-cell constraints. radius, when
    set, limits total Frobenius movement. A failed iteration cannot erase a
    successful one. Reports identify the chosen cycle and every rejection.
    """
    require(
        _positive(cap)
        and _positive(epsilon)
        and _positive(cap * epsilon)
        and type(cycles) is int
        and cycles > 0
        and (radius is None or _positive(radius))
        and (max_changes is None or (type(max_changes) is int and max_changes >= 0)),
        "invalid reweighting settings",
    )
    require(_matrix(weight), "invalid projection")
    base = torch.ones_like(weight, dtype=torch.double) if cost is None else cost
    price = base
    earlier = None
    best = None
    log = []
    chosen = None
    for i in range(cycles):
        q = repair(states, weight, accepted, margin, cap=cap, cost=price, **settings)
        step = dict(
            cycle=i,
            status=q.report["status"],
            changes=q.report["stored_changes"],
            constraints=len(q.report["constraints"]),
            unresolved=len(q.report["unresolved"]),
        )
        log.append(step)
        if q.weight is None:
            break
        delta = q.weight.double() - weight.double()
        length = float(delta.norm())
        require(math.isfinite(length), "movement overflow")
        step["norm"] = length
        changes = step["changes"]
        rank = (changes, length)
        if radius is not None and length > radius:
            step["status"] = "radius"
        elif max_changes is not None and changes > max_changes:
            step["status"] = "support limit"
        elif best is None or rank < best:
            best = rank
            chosen = (i, q)
        if not changes or (earlier is not None and torch.equal(q.weight, earlier)):
            break
        earlier = q.weight
        price = base.double() / (1.0 + delta.abs() / (cap * epsilon))
    if chosen is not None:
        index, win = chosen
        return Proposal(win.original, win.weight, dict(win.report, cycles=log, chosen=index))
    return Proposal(
        q.original, None, dict(q.report, status=log[-1]["status"], cycles=log, chosen=None)
    )
