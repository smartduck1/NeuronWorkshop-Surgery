"""Quantify projection leakage and refine stored factors under rounding."""

from __future__ import annotations
from safetensors.torch import save_file as _write_fresh
import math

from pathlib import Path

import torch

from safetensors.torch import load_file

from .wsp_factors import (
    PORTS,
    read_scales,
    combine,
    factors,
    inner,
    max_cos,
    metadata,
    new_file,
    norm,
    orth_error,
    pairs,
    port_matrix,
    project,
    split_svd,
    thin_svd,
)

from .wsp_surgery_doctor import LOOP, inspect_adapter


def refine_rows(stored, q, iterations=32, row_budget=0.0025):
    """Use quantization error feedback, keep the lowest feasible peak per row.

    Each row always has the unmodified value as a feasible fallback.
    """
    if not 0 < row_budget <= 0.1 or iterations < 0 or orth_error(q) > 1e-05:
        raise ValueError("Check budget, iteration count and port orthonormality")
    if not stored.is_floating_point() or not torch.isfinite(stored).all():
        raise ValueError("Expected finite floating point input rows")
    orig = stored.double()
    if orig.ndim != 2 or orig.size(1) != q.size(0):
        raise ValueError("Port dimension mismatch")
    n = orig.norm(dim=1).clamp_min(1e-30)
    best, current, shadow = (orig, orig, orig)

    def score(x):
        return (x @ q).abs().amax(1) / x.norm(dim=1).clamp_min(1e-30)

    low = score(best)
    for i in range(iterations):
        shadow = shadow - current @ q @ q.T
        current = shadow.to(stored.dtype).double()
        peaks = score(current)
        take = (peaks < low) & ((current - orig).norm(dim=1) <= row_budget * n)
        best = torch.where(take[:, None], current, best)
        low = torch.where(take, peaks, low)
    return best.to(stored.dtype).contiguous()


def blend_pair(base, first, second, q, gain1, gain2, slots=16):
    """Keep the base's top directions, then fit the two projected additions together."""
    A, B = base
    if not 0 < slots < min(A.shape[0], A.shape[1], B.shape[0]):
        raise ValueError("Need a positive reserve smaller than the base rank")
    if not math.isfinite(gain1) or not math.isfinite(gain2) or (not (gain1 or gain2)):
        raise ValueError("Expected finite gains and a nonzero edit")
    if A.size(0)>min(A.shape[1],B.shape[0])or norm((A.double(),B.double()))==0:
        raise ValueError("The base must be nonzero with rank no larger than its input and output widths")
    keep = A.size(0) - slots
    u, sv, v = thin_svd(A, B)
    a0, b0 = split_svd(u, sv, v, keep)
    ab, bb = combine((gain1, first), (gain2, second))
    forbidden = torch.cat([q, v[:keep].T], dim=1)
    Q, s, _ = torch.linalg.svd(forbidden, full_matrices=False)
    Q = Q[:, s > s[0] * 1e-09]
    add = (project(ab, Q), bb)
    u1, s1, v1 = thin_svd(*add)
    if (len(s1)<slots or not torch.isfinite(s1).all() or
        float(s1[slots-1]) <= max(1.e-14,1.e-10*norm((ab,bb)))):
        raise ValueError("No usable addition for requested reserve")
    a1, b1 = split_svd(u1, s1, v1, slots)
    return (
        torch.cat([a0, a1]),
        torch.cat([b0, b1], dim=1),
        float(sv[:keep].norm() / sv.norm()),
        float(s1[:slots].square().sum() / s1.square().sum()),
    )


@torch.inference_mode()
def blend_named(base_path,first_path,second_path,out_path,targets,*,slots,gain1=1.,gain2=1.,
                port_path=None,ports=PORTS,max_overlap=None,scales=(1.,1.,1.)):
    """Blend protected adapter reserves on literal module names in any supported factor format.

    Scales are the caller's forward multipliers for the three files where no
    explicit wsp_scales metadata exists. A nonempty protected basis is optional.
    Output carries the base scales. Stage the resulting ordinary adapter to
    bake its weights. Review and evaluate it before promotion.
    """
    import json
    paths=(base_path,first_path,second_path)
    states=[load_file(f)for f in paths]
    if len(scales)!=3 or any(not torch.isfinite(t).all()for d in states for t in d.values()):
        raise ValueError("Invalid scales or nonfinite factor input")
    maps=[pairs(d)for d in states]
    factors_by_file=[read_scales(f,p,s)for f,p,s in zip(paths,maps,scales)]
    requested=list(targets)
    if (not requested or len(set(requested))!=len(requested)or type(slots)is not int or
        any(set(requested)-set(p)for p in maps)):
        raise ValueError("Specify distinct common module names and an integer slot count")
    if max_overlap is not None and (port_path is None or not 0<=max_overlap<=1):
        raise ValueError("A numerical overlap bound requires a protected basis")
    q=port_matrix(load_file(port_path),ports)if port_path is not None else None
    if q is not None and orth_error(q)>1.e-5:raise ValueError("Use orthonormal protected columns")
    data=dict(states[0])
    details={}
    for name in requested:
        scale=factors_by_file[0][name]
        if not scale:raise ValueError("Disabled base module")
        code=[]
        for state,names,mul in zip(states,maps,factors_by_file):
            x,y=factors(state,names[name])
            code.append((x,y*(mul[name]/scale)))
        x,y=code[0]
        if (any((a.size(1),b.size(0))!=(x.size(1),y.size(0))for a,b in code)
            or (q is not None and x.size(1)!=q.size(0))):
            raise ValueError("Mismatched factor or port widths for "+name)
        protect=q if q is not None else x.new_empty((x.size(1),0))
        a,b,keep,frac=blend_pair(*code,protect,gain1,gain2,slots)
        ka,kb=maps[0][name]
        a=a.to(data[ka].dtype)
        b=b.to(data[kb].dtype)
        if a.shape!=x.shape or b.shape!=y.shape or not torch.isfinite(a).all()or not torch.isfinite(b).all():
            raise ValueError("A reserve does not fit at "+name)
        peak=None
        if q is not None:
            a[-slots:]=refine_rows(a[-slots:],q)
            peak=max_cos(a[-slots:],q)
            if max_overlap is not None and peak>max_overlap:raise ValueError("Stored overlap exceeded")
        if not (torch.count_nonzero(a[-slots:],dim=1).bool() &
                torch.count_nonzero(b[:,-slots:],dim=0).bool()).all():
            raise ValueError("An inserted direction vanished in storage")
        data[ka]=a.contiguous()
        data[kb]=b.contiguous()
        details[name]=dict(retained_base_norm=keep,retained_residual_energy=frac,overlap=peak)
    meta=metadata(base_path)
    meta.update(wsp_slots=str(slots),wsp_scales=json.dumps(factors_by_file[0],sort_keys=True,
                                                         allow_nan=False),wsp_reserves=json.dumps(requested))
    with new_file(out_path)as temp:
        _write_fresh(data,temp,metadata=meta)
        reloaded=load_file(temp)
        if any(not torch.equal(m,reloaded[k])for k,m in data.items()):
            raise ValueError("Adapter readback mismatch")
        validation=inspect_adapter(temp,base_path,port_path or "",ports=ports)
        if validation["verdict"]=="FAIL":raise ValueError(str(validation["warnings"]))
    return dict(modules=details,verdict=validation["verdict"],warnings=validation["warnings"])


@torch.inference_mode()
def build_coda(
    base_path, first_path, second_path, port_path, out_path, gain1=0.4, gain2=0.15, slots=16
):
    base, first, second = [load_file(p) for p in (base_path, first_path, second_path)]
    q = port_matrix(load_file(port_path))
    if orth_error(q) > 1e-05 or metadata(base_path).get("format") != LOOP:
        raise ValueError("Requires a Qwen4 loop and orthonormal ports")
    if any(
        (not torch.isfinite(t).all() for group in (base, first, second) for t in group.values())
    ):
        raise ValueError("Invalid source values")
    pb, p1, p2 = map(pairs, (base, first, second))
    targets = sorted((n for n in pb if n.startswith("coda_lora.universal.")))
    if len(targets) != 24 or any((n not in p1 or n not in p2 for n in targets)):
        raise ValueError("Require 24 matching universal coda pairs")
    out, before, after, keeps, fractions = (dict(base), [], [], [], [])
    for name in targets:
        ka, kb = pb[name]
        A, B, keep, frac = blend_pair(
            factors(base, pb[name]),
            factors(first, p1[name]),
            factors(second, p2[name]),
            q,
            gain1,
            gain2,
            slots,
        )
        A, B = (A.to(base[ka].dtype), B.to(base[kb].dtype))
        before.append(max_cos(A[-slots:], q))
        A[-slots:] = refine_rows(A[-slots:], q)
        after.append(max_cos(A[-slots:], q))
        out[ka], out[kb] = (A.contiguous(), B.contiguous())
        keeps.append(keep)
        fractions.append(frac)
    meta = metadata(base_path)
    meta.update(
        h200_blend_base=Path(base_path).stem,
        h200_blend_v1_scale=str(gain1),
        h200_blend_rec_scale=str(gain2),
        wsp_slots=str(slots),
        wsp_precision="feedback-v1",
    )
    with new_file(out_path) as tmp:
        _write_fresh(out, tmp, metadata=meta)
        doc = inspect_adapter(tmp, base_path, port_path)
        if doc["verdict"] == "FAIL" or doc["core_max_delta_vs_base"] != 0:
            raise ValueError(str(doc["warnings"]))
    return dict(
        out_path=str(out_path),
        v1_scale=gain1,
        rec_scale=gain2,
        fused_coda=len(targets),
        min_c3_energy_preserved=min(keeps),
        min_edit_energy_fraction=min(fractions),
        rounded_peak_before=max(before),
        new_slot_port_crosstalk=max(after),
        doctor_core_max=doc["core_max_delta_vs_base"],
        doctor_coda_max=doc["coda_max_delta_vs_base"],
        doctor_warnings=doc["warnings"],
    )


@torch.inference_mode()
def refine_c7(path, ports, out_path, slots=16):
    """Repair just the C7 reserve, preserving every inherited row and all B factors."""
    sd, meta = (load_file(path), metadata(path))
    if meta.get("format") != LOOP or "h200_blend_rec_scale" not in meta:
        raise ValueError("Expected a C7 blend, refuse to infer reserved rows in a stock loop")
    if slots != int(meta.get("wsp_slots", "16")) or not 0 < slots < 128:
        raise ValueError("Reserved width mismatch")
    q = port_matrix(load_file(ports))
    out, records, changes = (dict(sd), {}, set())
    for name, (ka, kb) in pairs(sd).items():
        if not name.startswith("coda_lora.universal."):
            continue
        before = sd[ka][-slots:]
        after = refine_rows(before, q)
        B = sd[kb][:, -slots:].double()
        ratio = norm((after.double() - before.double(), B)) / max(norm((before.double(), B)), 1e-30)
        records[name] = dict(
            before=max_cos(before, q), after=max_cos(after, q), relative_edit_drift=ratio
        )
        if ratio > 0.003 or records[name]["after"] > records[name]["before"] + 1e-12:
            raise ValueError(f"Edit drift or overlap budget exceeded: {name}")
        out[ka] = sd[ka].clone()
        out[ka][-slots:] = after
        changes.add(ka)
    if len(changes) != 24:
        raise ValueError("Incomplete coda")
    meta.update(wsp_precision="feedback-v1", wsp_slots=str(slots))
    with new_file(out_path) as temp:
        _write_fresh(out, temp, metadata=meta)
        stored = load_file(temp)
        if stored.keys() != sd.keys() or any(
            (
                not torch.equal(v[:-slots], stored[k][:-slots])
                if k in changes
                else not torch.equal(v, stored[k])
                for k, v in sd.items()
            )
        ):
            raise RuntimeError("Unexpected change outside reserve")
        if any((not torch.equal(v, stored[k]) for k, v in out.items())):
            raise RuntimeError("Round-trip mismatch")
        del stored
        check = inspect_adapter(temp, path, ports)
        if check["verdict"] == "FAIL":
            raise ValueError(str(check["warnings"]))
    return dict(
        layers=records,
        max_before=max((r["before"] for r in records.values())),
        max_after=max((r["after"] for r in records.values())),
        max_edit_drift=max((r["relative_edit_drift"] for r in records.values())),
        unchanged_tensors=len(sd) - len(changes),
        verdict=check["verdict"],
        warnings=check["warnings"],
    )


@torch.inference_mode()
def mixing_table(first, second):
    """Three Grams per target suffice for exact two-adapter Frobenius previews."""
    sd, td = (load_file(first), load_file(second))
    a, b = (pairs(sd), pairs(td))
    rows = []
    for n in sorted(a.keys() & b.keys()):
        x, y = (factors(sd, a[n]), factors(td, b[n]))
        if not all((torch.isfinite(t).all() for t in (*x, *y))):
            raise ValueError("nonfinite factor " + n)
        xx, yy, xy = (inner(x, x), inner(y, y), inner(x, y))
        rows.append(dict(name=n, xx=xx, yy=yy, xy=xy, cos=xy / max((xx * yy) ** 0.5, 1e-30)))
    if not rows:
        raise ValueError("No matching adapters")
    return rows
