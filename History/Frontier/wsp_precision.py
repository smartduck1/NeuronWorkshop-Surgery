"""Stored-precision port correction and rank-space Qwen4 compilation."""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from wsp_factors import (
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
from wsp_surgery_doctor import LOOP, inspect_adapter


def refine_rows(stored, q, iterations=32, row_budget=0.0025):
    """Use quantization error feedback, keep the lowest feasible peak per row.

    Each row always has the unmodified value as a feasible fallback.
    """
    if not 0 < row_budget <= 0.1 or iterations < 0 or orth_error(q) > 1e-5:
        raise ValueError("Check budget, iteration count and port orthonormality")
    if not stored.is_floating_point() or not torch.isfinite(stored).all():
        raise ValueError("Expected finite floating point input rows")
    orig = stored.double()
    if orig.ndim != 2 or orig.size(1) != q.size(0):
        raise ValueError("Port dimension mismatch")
    n = orig.norm(dim=1).clamp_min(1e-30)
    best, current, shadow = orig, orig, orig

    def score(x):
        return (x @ q).abs().amax(1) / x.norm(dim=1).clamp_min(1e-30)

    low = score(best)
    for i in range(iterations):
        shadow = shadow - (current @ q) @ q.T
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
    if not math.isfinite(gain1) or not math.isfinite(gain2) or not (gain1 or gain2):
        raise ValueError("Expected finite gains and a nonzero edit")
    keep = A.size(0) - slots
    u, sv, v = thin_svd(A, B)
    a0, b0 = split_svd(u, sv, v, keep)
    ab, bb = combine((gain1, first), (gain2, second))
    forbidden = torch.cat([q, v[:keep].T], dim=1)
    # Rank-revealing SVD avoids inventing constraints for dependent directions.
    Q, s, _ = torch.linalg.svd(forbidden, full_matrices=False)
    Q = Q[:, s > s[0] * 1e-9]
    add = (project(ab, Q), bb)
    u1, s1, v1 = thin_svd(*add)
    if len(s1) < slots or not float(s1[0]) > 0:
        raise ValueError("No usable addition for requested reserve")
    a1, b1 = split_svd(u1, s1, v1, slots)
    return (
        torch.cat([a0, a1]),
        torch.cat([b0, b1], dim=1),
        float(sv[:keep].norm() / sv.norm()),
        float(s1[:slots].square().sum() / s1.square().sum()),
    )


@torch.inference_mode()
def build_coda(
    base_path, first_path, second_path, port_path, out_path, gain1=0.40, gain2=0.15, slots=16
):
    base, first, second = [load_file(p) for p in (base_path, first_path, second_path)]
    q = port_matrix(load_file(port_path))
    if orth_error(q) > 1e-5 or metadata(base_path).get("format") != LOOP:
        raise ValueError("Requires a Qwen4 loop and orthonormal ports")
    if any(not torch.isfinite(t).all() for group in (base, first, second) for t in group.values()):
        raise ValueError("Invalid source values")
    pb, p1, p2 = map(pairs, (base, first, second))
    targets = sorted(n for n in pb if n.startswith("coda_lora.universal."))
    if len(targets) != 24 or any(n not in p1 or n not in p2 for n in targets):
        raise ValueError("Require 24 matching universal coda pairs")
    out, before, after, keeps, fractions = dict(base), [], [], [], []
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
        A, B = A.to(base[ka].dtype), B.to(base[kb].dtype)
        before.append(max_cos(A[-slots:], q))
        A[-slots:] = refine_rows(A[-slots:], q)
        after.append(max_cos(A[-slots:], q))
        out[ka], out[kb] = A.contiguous(), B.contiguous()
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
        save_file(out, tmp, metadata=meta)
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
    sd, meta = load_file(path), metadata(path)
    if meta.get("format") != LOOP or "h200_blend_rec_scale" not in meta:
        raise ValueError("Expected a C7 blend, refuse to infer reserved rows in a stock loop")
    if slots != int(meta.get("wsp_slots", "16")) or not 0 < slots < 128:
        raise ValueError("Reserved width mismatch")
    q = port_matrix(load_file(ports))
    out, records, changes = dict(sd), {}, set()
    for name, (ka, kb) in pairs(sd).items():
        if not name.startswith("coda_lora.universal."):
            continue
        before = sd[ka][-slots:]
        after = refine_rows(before, q)
        B = sd[kb][:, -slots:].double()
        ratio = norm(((after.double() - before.double()), B)) / max(norm((before.double(), B)), 1e-30)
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
        save_file(out, temp, metadata=meta)
        stored = load_file(temp)
        if stored.keys() != sd.keys() or any(
            not torch.equal(v[:-slots], stored[k][:-slots])
            if k in changes
            else not torch.equal(v, stored[k])
            for k, v in sd.items()
        ):
            raise RuntimeError("Unexpected change outside reserve")
        if any(not torch.equal(v, stored[k]) for k, v in out.items()):
            raise RuntimeError("Round-trip mismatch")
        del stored
        check = inspect_adapter(temp, path, ports)
        if check["verdict"] == "FAIL":
            raise ValueError(str(check["warnings"]))
    return dict(
        layers=records,
        max_before=max(r["before"] for r in records.values()),
        max_after=max(r["after"] for r in records.values()),
        max_edit_drift=max(r["relative_edit_drift"] for r in records.values()),
        unchanged_tensors=len(sd) - len(changes),
        verdict=check["verdict"],
        warnings=check["warnings"],
    )


@torch.inference_mode()
def mixing_table(first, second):
    """Three Grams per target suffice for exact two-adapter Frobenius previews."""
    sd, td = load_file(first), load_file(second)
    a, b = pairs(sd), pairs(td)
    rows = []
    for n in sorted(a.keys() & b.keys()):
        x, y = factors(sd, a[n]), factors(td, b[n])
        if not all(torch.isfinite(t).all() for t in (*x, *y)):
            raise ValueError("nonfinite factor " + n)
        xx, yy, xy = inner(x, x), inner(y, y), inner(x, y)
        rows.append(dict(name=n, xx=xx, yy=yy, xy=xy, cos=xy / max((xx * yy) ** 0.5, 1e-30)))
    if not rows:
        raise ValueError("No matching adapters")
    return rows
