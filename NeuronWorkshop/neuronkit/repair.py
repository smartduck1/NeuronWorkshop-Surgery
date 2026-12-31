"""Fit, audit and optionally stage a native gate repair without running model code from a file."""

from pathlib import Path
import json
import math
import torch
from .gate_repair import _mat, _check, quiet_projection
from .graft import Surgery, _ids, _linear


@torch.no_grad()
def assess(weight, edited, signals, guards, *, margin=4.0, tolerance=0.02):
    """Inspect the weakest row on each example. Rows of a gate are independent constraints."""
    old = _mat(weight, "weight")
    new = _mat(edited, "edited", old.size(1))
    x = _mat(signals, "signals", old.size(1))
    t = _mat(guards, "guards", old.size(1))
    _check(
        old.shape == new.shape and new.device == x.device == old.device == t.device,
        "incompatible matrices",
    )
    _check(
        math.isfinite(margin) and math.isfinite(tolerance) and 0 <= tolerance < margin,
        "bad margin",
    )
    before, after = x @ old.T, x @ new.T
    a, b = t @ old.T, t @ new.T
    _check(
        all(z.isfinite().all() for z in (before, after, a, b)), "nonfinite projections"
    )
    changed = (before > 0) != (after > 0)
    shift = (after - before).double().norm(dim=0) / before.double().norm(
        dim=0
    ).clamp_min(1.0e-10)
    return dict(
        signals=len(x),
        guards=len(t),
        rows=len(old),
        signal_flips=int(changed.any(1).sum()),
        worst_relative_shift=float(shift.max()),
        guard_open_before=int((a > 0).any(1).sum()),
        guard_open_after=int((b > 0).any(1).sum()),
        margin_failures=int((b > -margin + tolerance).any(1).sum()),
        guard_peak_after=float(b.max()),
    )


@torch.no_grad()
def repair_bank(
    weight,
    signals,
    guards,
    eval_signals,
    eval_guards,
    *,
    ridge=0.2,
    margin=4.0,
    tolerance=0.02,
    max_shift=0.05,
    max_steps=128,
    boundary=0.0,
):
    """Project identical rows once. Evaluate separately supplied matrices only after the fit.
    Refuse to export any weights when local protection tests fail.
    """
    _check(math.isfinite(max_shift) and max_shift >= 0, "invalid shift cap")
    _check(
        isinstance(weight, torch.Tensor)
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16),
        "use fp32, fp16 or bf16 weights",
    )
    _mat(weight, "weight")
    unique, index = torch.unique(weight.detach().float(), dim=0, return_inverse=True)
    fitted, details = quiet_projection(
        unique.to(weight.dtype),
        signals,
        guards,
        ridge=ridge,
        margin=margin,
        tolerance=tolerance,
        max_steps=max_steps,
        boundary=boundary,
    )
    result = fitted.index_select(0, index).contiguous()
    report = dict(
        fits=details,
        row_to_fit=index.tolist(),
        margin=margin,
        tolerance=tolerance,
        max_shift=max_shift,
        ridge=ridge,
        boundary=boundary,
        max_steps=max_steps,
        dtype=str(weight.dtype),
        reasons=[],
    )
    for name, x, t in [
        ("fit", signals, guards),
        ("evaluation", eval_signals, eval_guards),
    ]:
        stats = assess(weight, result, x, t, margin=margin, tolerance=tolerance)
        report[name] = stats
        for field in ["signal_flips", "margin_failures"]:
            if stats[field]:
                report["reasons"].append(name + " " + field)
        if stats["worst_relative_shift"] > max_shift:
            report["reasons"].append(name + " shift")
    report["accepted_locally"] = not report["reasons"]
    return (result if report["accepted_locally"] else None), report


def repair_plan(
    model,
    name,
    indices,
    signals,
    guards,
    eval_signals,
    eval_guards,
    *,
    gain=1.0,
    **kwargs,
):
    """Fit rows of an unbiased Linear serving as a SiLU gate. Returns an inactive Surgery plan or None.
    The reference signal drives include any requested gain. Test the whole model against its original.
    """
    layer = _linear(model, name)
    _check(
        not model.training and not layer.training and layer.bias is None,
        "use an eval model and a bias-free gate",
    )
    _check(math.isfinite(gain) and gain > 0, "invalid gain")
    ids = _ids(indices, layer.out_features)
    base = layer.weight.detach().index_select(0, ids.to(layer.weight.device)).cpu()
    target = (base.float() * gain).to(base.dtype)
    out, r = repair_bank(target, signals, guards, eval_signals, eval_guards, **kwargs)
    r.update(module=name, indices=ids.tolist(), gain=gain)
    if out is None:
        return None, r
    return Surgery(model).stage(name + ".weight", 0, ids, out), r


def run(source, destination, **kwargs):
    import numpy as np
    from safetensors.torch import save

    fields = ("weight", "signals", "guards", "eval_signals", "eval_guards")
    with np.load(source, allow_pickle=False) as data:
        _check(
            all(k in data.files for k in fields),
            "required arrays: " + ", ".join(fields),
        )
        arrays = [data[k] for k in fields]
        _check(
            all(a.dtype in (np.float16, np.float32) for a in arrays),
            "expected floating fp16 or fp32 arrays",
        )
        value, report = repair_bank(*(torch.from_numpy(a) for a in arrays), **kwargs)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if value is None:
        raise ValueError(
            "Rejected by local checks. See " + str(destination / "report.json")
        )
    with (destination / "gate.safetensors").open("xb") as f:
        f.write(save({"weight": value}))
    ev = report["evaluation"]
    print(
        "Evaluation guard openings",
        ev["guard_open_before"],
        "->",
        ev["guard_open_after"],
        "| changed signal signs",
        ev["signal_flips"],
        "| full model replay still required",
    )
    return report
