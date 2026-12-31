"""Fit new neurons through existing outgoing weights and two residual norms.

The calibration model is a bias-free, scaled, SiLU-gated MLP with unit
normalization. All new channels compete with the previous neurons. The
five arrays can be installed by width.widen, tiles.tiled or tiles.extend.
This module has no tokenizer and does no inference-time answer routing.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .graft import _require
from .systems import finite
from .ranking import _matrix, _expand, _accept, gaps
from .insulation import design
from .active_rank import repair
from .relay import relay, transport, normalized


@dataclass(frozen=True)
class Implant:
    parts: tuple | None
    report: dict


def _number(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _linear(x, w):
    t = torch.double if w.dtype == torch.double else torch.float
    return F.linear(x.to(t), w.to(t)).to(w.dtype)


def _hidden(x, parts, host_scale):
    g, u, d, a, b = parts
    drive = F.silu(_linear(x, g) * (a * host_scale))
    _require(finite(drive), "nonfinite gate")
    return drive, b * host_scale


def _activation(x, up, drive, scale):
    h = drive * (_linear(x, up) * scale)
    _require(finite(h), "hidden activation overflow")
    return h


def _states(x, z, power, rate, read):
    _require(
        _matrix(x)
        and _matrix(z)
        and x.shape == z.shape
        and _matrix(read)
        and read.size(0) == x.size(1)
        and read.size(1) > 1
        and all(
            isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and v.device == x.device
            and finite(v)
            for v in (z, power, rate, read)
        )
        and power.shape == (len(x),)
        and power.min() >= 0
        and rate.shape == (x.size(1),),
        "invalid calibration panel",
    )


def _patch(x, parts, host_scale):
    _require(
        isinstance(parts, (tuple, list))
        and len(parts) == 5
        and _matrix(parts[0])
        and _number(host_scale),
        "invalid bank",
    )
    h = len(parts[0])
    d = x.size(1)
    _require(
        all(
            isinstance(v, torch.Tensor)
            and v.is_floating_point()
            and v.dtype == parts[0].dtype
            and v.device == x.device
            and v.shape == shape
            and finite(v)
            for v, shape in zip(parts, ((h, d), (h, d), (d, h), (h,), (h,)), strict=True)
        ),
        "incompatible bank",
    )
    return h


def _step(x, z, p, rate, read, saved, up, down, drive, scale, eps, mid_eps):
    # In exact arithmetic the prior contribution is multiplied by a
    # common inverse-length ratio. Real output kernels can round each
    # product independently and must be tested after this estimate.
    act = _activation(x, up, drive, scale).double()
    extra = act.square().sum(1)
    total = p.double() + extra
    div = torch.rsqrt(total + mid_eps)
    share = extra / (total + mid_eps)
    w = z.double() * ((p.double() + mid_eps).sqrt() * div)[:, None]
    w.addmm_(act * div[:, None], down.double().T)
    state = normalized(x.double(), w, rate.double(), eps=eps)
    delta = state - saved
    shifts = delta @ read.double()
    _require(finite(shifts), "nonfinite trial")
    return (
        shifts,
        w,
        total,
        act,
        dict(
            peak_energy_share=float(share.max()),
            peak_activation=float(act.abs().max()),
            max_state_shift=float(delta.norm(dim=1).max()),
            peak_score_shift=float(shifts.abs().max()),
        ),
    )


@torch.no_grad()
def forecast(x, z, power, rate, read, parts, *, host_scale=1.0, eps=1e-6, mid_eps=1e-6):
    """Predict finite score changes, reusing the old normalized output.

    x is the input to the MLP, z its actual output before the post-MLP
    norm, power the squared norm of its old gated activity before the
    inner norm. read has one output direction per column. This includes
    input and activation rounding to the bank dtype. The shared direction
    update and the two norms use float64. Check every finalist on the host.
    """
    _states(x, z, power, rate, read)
    _patch(x, parts, host_scale)
    _require(_number(eps) and _number(mid_eps), "expected positive stabilizers")
    drive, scale = _hidden(x, parts, host_scale)
    saved = normalized(x.double(), z.double(), rate.double(), eps=eps)
    y, _, _, _, audit = _step(
        x, z, power, rate, read, saved, parts[1], parts[2], drive, scale, eps, mid_eps
    )
    return y, audit


@torch.no_grad()
def fit(
    x,
    z,
    power,
    rate,
    read,
    initial,
    accepted,
    quiet,
    *,
    columns=None,
    margin=0.1,
    host_scale=1.0,
    gate_gain=256.0,
    gate_options=None,
    send_gain=8.0,
    dtype=None,
    eps=1e-6,
    mid_eps=1e-6,
    clearance=0.02,
    iterations=4,
    rank_options=None,
    max_shift=None,
    max_bytes=1024**3,
):
    """Fit an internal bank on active calibration rows and separate quiet rows.

    See forecast for units. Supply measured initial logits [rows,outputs].
    columns selects the read directions for the learned outgoing inverse.
    Other independent read directions receive zero average derivative and
    their actual local derivatives are included during optimization. Use
    rank_options for metric, passes, add, limit, iterations or radius.
    gate_options are passed to insulation.design. Rejected proposals have
    parts=None. Quiet examples must give exactly zero stored SiLU activity.
    This deliberately strict check depends on dtype and does not guarantee
    silence on new states. No held-out labels belong in this function.

    max_bytes bounds the major tensors per stage, excluding caller inputs,
    reports, BLAS scratch and allocator caches. Limit directions and use
    representative calibration states before scaling up to large panels.
    """
    _states(x, z, power, rate, read)
    n, d = x.shape
    c = read.size(1)
    _require(
        _matrix(initial)
        and initial.device == x.device
        and initial.shape == (n, c)
        and _matrix(quiet)
        and quiet.device == x.device
        and quiet.dtype == x.dtype
        and quiet.size(1) == d
        and all(_number(a) for a in (host_scale, gate_gain, send_gain, eps, mid_eps, clearance))
        and (max_shift is None or _number(max_shift))
        and type(iterations) is int
        and iterations > 0
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid fitting arguments",
    )
    dtype = x.dtype if dtype is None else dtype
    _require(
        dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        "unsupported weight type",
    )
    keep = list(range(c)) if columns is None else list(columns)
    _require(
        keep
        and all(type(i) is int and 0 <= i < c for i in keep)
        and len(set(keep)) == len(keep)
        and d >= c,
        "invalid read directions",
    )
    remaining = [i for i in range(c) if i not in keep]
    h = len(keep)
    gate_options = {} if gate_options is None else gate_options
    rank_options = {} if rank_options is None else rank_options
    _require(
        isinstance(gate_options, dict)
        and set(gate_options)
        <= {
            "low",
            "high",
            "off",
            "ridge",
            "reserve",
            "limit",
            "chunk",
            "max_norm",
            "passes",
            "iterations",
        }
        and isinstance(rank_options, dict)
        and set(rank_options) <= {"metric", "passes", "add", "limit", "iterations", "radius"},
        "unknown fit setting",
    )
    # Reused panel, gate matrices, moments of the trial and search.
    main = 8 * (
        12 * n * d + 16 * n * (h + c) + 6 * n * c * h + 10 * d * (c + h) + 4 * len(quiet) * (d + h)
    )
    _require(main < max_bytes, "implant exceeds workspace")
    spare = max_bytes - main
    target = _expand(margin, n, x)
    _require((target > 0).all(), "nonpositive margin")
    ok = _accept(accepted, initial)
    initial = initial.double()
    a = x.new_full((h,), gate_gain / host_scale, dtype=dtype)
    b = x.new_full((h,), 1.0 / host_scale, dtype=dtype)
    _require(finite(a) and finite(b) and (b * host_scale > 0).all(), "invalid projected scale")
    # Require a genuinely silent drive in the chosen storage type. Test
    # the actual stored activation separately even with this margin.
    default_off = 32.0 if dtype == torch.float16 else 800.0 if dtype == torch.float64 else 120.0
    options = dict(off=default_off)
    options.update(gate_options)
    gate = design(
        x, quiet, gain=float((a * host_scale)[0]), dtype=dtype, max_bytes=spare, **options
    )
    details = dict(
        gate=gate.report,
        columns=keep,
        channels=h,
        active=n,
        protected=len(quiet),
        storage=str(dtype),
        trajectory=[],
        estimate_shared=main,
        host_replay_required=True,
    )

    def result(status, bank=None):
        return Implant(bank, dict(status=status, **details))

    if gate.weight is None:
        return result("gate")
    g = gate.weight.expand(h, -1).contiguous()
    u = torch.zeros_like(g)
    bare = (g, u, None, a, b)
    quiet_drive, _ = _hidden(quiet, bare, host_scale)
    details["awake"] = int(quiet_drive.any(1).sum())
    if details["awake"]:
        return result("leakage")
    del quiet_drive
    drive, scale = _hidden(x, bare, host_scale)
    if (drive <= 0).any():
        return result("suppressed")
    routing = relay(
        x,
        z,
        rate,
        read[:, keep],
        quiet=read[:, remaining] if remaining else None,
        eps=eps,
        max_bytes=spare,
    )
    down = (routing.weight * send_gain).to(dtype).contiguous()
    details["inverse_error"] = routing.residual
    if not finite(down):
        return result("output overflow")
    saved = normalized(x.double(), z.double(), rate.double(), eps=eps)

    def state(u):
        shift, w, p, act, row = _step(
            x, z, power, rate, read, saved, u, down, drive, scale, eps, mid_eps
        )
        score = initial + shift
        gap = gaps(score, ok)
        missing = (target - gap).clamp_min(0)
        row.update(
            missed=int((missing > 0).sum()),
            worst=float(missing.max()),
            sum_of_squares=float(missing.square().sum()),
            minimum=float(gap.min()),
        )
        _require(math.isfinite(row["sum_of_squares"]), "unstable residual")
        return score, w, p, act, row

    score, w, p, act, audit = state(u)
    details["trajectory"].append(audit)
    for _ in range(iterations):
        if not audit["missed"]:
            break
        k = transport(
            x,
            w,
            rate,
            read,
            down,
            power=p,
            activation=act,
            gate=drive.double() * scale.double(),
            eps=eps,
            mid_eps=mid_eps,
            max_bytes=spare,
        )
        solution = repair(
            x,
            u,
            ok,
            target,
            initial=score,
            transport=k,
            clearance=clearance,
            max_bytes=spare,
            **rank_options,
        )
        del k
        audit["solver"] = solution.report["status"]
        audit["support"] = solution.report["active"]
        if solution.weight is None:
            details["unresolved"] = solution.report["unresolved"]
            return result("linear solve")
        accepted_step = False
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = torch.lerp(u.double(), solution.weight.double(), step).to(dtype)
            test = state(trial)
            step_record = test[-1]
            if max_shift is not None and step_record["max_state_shift"] > max_shift:
                continue
            if step_record["sum_of_squares"] < audit["sum_of_squares"]:
                accepted_step = True
                u = trial
                score, w, p, act, audit = test
                audit["step"] = step
                details["trajectory"].append(audit)
                break
        if not accepted_step:
            return result("no descent")
    if audit["missed"]:
        return result("unresolved")
    return result("candidate", tuple(t.detach().clone() for t in (g, u, down, a, b)))
