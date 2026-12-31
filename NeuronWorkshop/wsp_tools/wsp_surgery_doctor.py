#!/usr/bin/env python3
"""Read-only structural, drift and stored-precision checks for local WSP adapters."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .wsp_factors import (
    PORTS,
    read_scales,
    factors,
    inner,
    max_cos,
    metadata,
    norm,
    orth_error,
    pairs,
    port_matrix,
)

LOOP = "strata_dual_coda_loop_v1"


def check_loop(sd, meta, problems):
    """Check the complete dual-pass, dual-coda layout used by the local Qwen4 ledger."""
    if meta.get("format") != LOOP:
        problems.append("missing loop format " + LOOP)
    if meta.get("r_lora") != "128" or meta.get("r_mix") != "56":
        problems.append("expected r_lora=128 and r_mix=56 for this loop")
    shapes = {"meta.cd_omega": (12,)}
    for i in range(12, 40):
        if i < 28:
            for suffix, shape in (
                ("mix_a", (56, 8192)),
                ("mix_b", (8192, 56)),
                ("gate", (4, 2048)),
                ("norm", (8192,)),
            ):
                shapes[f"mixers.{i}.{suffix}.weight"] = shape
        names = (
            ("core_lora.pass_1", "core_lora.pass_2")
            if i < 28
            else ("coda_lora.universal", "coda_lora.compact")
        )
        for family in names:
            for layer in ("attn", "mlp"):
                shapes[f"{family}.{i}.{layer}_a.weight"] = (128, 2048)
                shapes[f"{family}.{i}.{layer}_b.weight"] = (2048, 128)
    bad = [
        k
        for k, shape in shapes.items()
        if k not in sd or sd[k].shape != shape or sd[k].dtype != torch.bfloat16
    ]
    if bad:
        problems.append(
            f"{len(bad)} missing or wrong shape/dtype in local loop: {bad[:3]}"
        )


@torch.inference_mode()
def inspect_adapter(path, base_path="", wsp_path="", *, ports=PORTS, expected=None, legacy=None):
    """Inspect a named LoRA file. Optionally require an explicit tensor layout.

    expected maps tensor keys to shapes or to {"shape": [...], "dtype": "float32"}.
    Supply ports to describe a custom protected basis. The legacy dual-coda
    layout is checked only for the tagged or recognized legacy format.
    """
    sd, meta = load_file(path), metadata(path)
    base = load_file(base_path) if base_path else {}
    warnings, errors = [], []
    if not isinstance(ports,(tuple,list)) or not ports or len(ports)!=len(set(ports)):
        raise ValueError("Expected a nonempty list of port names")
    if expected is not None:
        if not isinstance(expected,dict)or not expected:raise ValueError("Supply a nonempty layout")
        for name,spec in expected.items():
            if not isinstance(spec,dict):spec={"shape":spec}
            if set(spec)-{"shape","dtype"} or "shape"not in spec:
                raise ValueError("Expected shape and optional dtype")
            if name not in sd or list(sd[name].shape)!=list(spec["shape"]) or (
                    "dtype"in spec and str(sd[name].dtype).split(".")[-1]!=spec["dtype"]):
                errors.append("Tensor layout mismatch for "+name)
    fp, bp = pairs(sd, errors), pairs(base, errors)
    scales=read_scales(path,fp)
    scales_before=read_scales(base_path,bp) if base_path else {}
    if not fp and not any(k in sd for k in ports):
        errors.append("no supported LoRA pairs or port bundle")
    bad = {k for k, v in sd.items() if not v.numel() or not torch.isfinite(v).all()}
    zeros = [k for k, v in sd.items() if not v.count_nonzero()]
    if bad:
        errors.append(f"empty or nonfinite tensors: {sorted(bad)[:5]}")
    if zeros:
        warnings.append(f"{len(zeros)} all-zero tensors: {zeros[:5]}")
    if any(not torch.isfinite(v).all() for v in base.values()):
        errors.append("nonfinite baseline")
    if legacy is not None and type(legacy)is not bool:raise ValueError("legacy must be boolean")
    is_loop = (meta.get("format")==LOOP or
               (legacy is True or (legacy is None and "meta.cd_omega"in sd and
                "core_lora.pass_1.12.attn_a.weight" in sd and meta.get("format")!="q4_loop_additive_v1")))
    if is_loop:
        check_loop(sd, meta, errors)
    if base_path and (not bp or not bp.keys() & fp.keys()):
        errors.append("baseline has no matching LoRA pairs")
    embedded = any(k in sd for k in ports)
    q, ortho = None, None
    try:
        if embedded or wsp_path:
            if wsp_path and embedded:
                other = port_matrix(load_file(wsp_path),ports)
                if not torch.equal(port_matrix(sd,ports), other):
                    errors.append("external ports differ from embedded ports")
            q = port_matrix(sd if embedded else load_file(wsp_path),ports)
            ortho = orth_error(q)
            if ortho >= 1e-5:
                errors.append(f"port Gram max error {ortho:.3g}")
            if is_loop and (q.shape != (2048, 224)):
                errors.append("expected Qwen4 ports [2048,224]")
    except ValueError as exc:
        errors.append(str(exc))
    if is_loop and q is None:
        warnings.append("loop ports not supplied, crosstalk unchecked")
    details, ins, outs = {}, [], []
    for name, (a, b) in fp.items():
        if a in bad or b in bad:
            continue
        A,B=factors(sd,(a,b))
        B=B*scales[name]
        f=(A,B)
        size = norm(f)
        if not size:
            warnings.append("zero product: " + name)
        rec = dict(scale=scales[name],rank=A.size(0), shape=[B.size(0), A.size(1)], fro=size)
        if q is not None:
            if A.size(1) == q.size(0):
                ins.append(max_cos(A, q))
                rec["input_cos"] = ins[-1]
            if B.size(0) == q.size(0):
                outs.append(max_cos(B.T, q))
                rec["output_cos"] = outs[-1]
        if name in bp:
            prior_a,prior_b=factors(base,bp[name])
            src=(prior_a,prior_b*scales_before[name])
            if (A.size(1), B.size(0)) != (src[0].size(1), src[1].size(0)):
                errors.append("baseline dimensions differ for " + name)
            elif all(torch.isfinite(v).all() for v in src):
                n0 = norm(src)
                same = scales_before[name]==scales[name] and all(
                    v.dtype == base[k].dtype and torch.equal(v, base[k])
                    for v, k in zip((sd[a], sd[b]), bp[name])
                )
                dot = inner(src, f)
                distance = 0.0 if same else max(0.0, size**2 + n0**2 - 2 * dot) ** 0.5
                rec.update(
                    relative_drift=distance / max(1e-12, n0),
                    unchanged=same,
                    cosine=min(1.0, max(-1.0, dot / (size * n0)))
                    if size * n0
                    else None,
                )
        details[name] = rec
    if q is not None and fp and not ins and not outs:
        errors.append("no adapter dimension matches the supplied port space")
    added = sorted(fp.keys() - bp.keys()) if base_path else []
    removed = sorted(bp.keys() - fp.keys()) if base_path else []
    if added or removed:
        warnings.append(f"module set changed (+{len(added)}, -{len(removed)})")
    if max(ins + outs, default=0.0) > 1e-4:
        warnings.append(
            "PORT CROSSTALK: stored whole-factor cosine exceeds 1e-4. Compare inherited directions separately."
        )
    wm = {}
    if "wsp.wm.O" in sd and "wsp.wm.O" not in bad:
        o = sd["wsp.wm.O"].double()
        if o.ndim != 2 or any(
            k not in sd or sd[k].shape != o.shape
            for k in ("wsp.wm.Q", "wsp.wm.K", "wsp.wm.V")
        ):
            errors.append("incomplete or incompatible WhiteMatter quartet")
        else:
            wm.update(
                wm_O_norm=float(o.norm()), wm_O_col_max=float(o.norm(dim=0).max())
            )
            if q is not None and o.size(0) == q.size(0):
                wm["wm_O_port_crosstalk"] = max_cos(o.T, q)
            if wm["wm_O_col_max"] > 0.35:
                warnings.append("WM SCALE RISK: wm.O column norm exceeds 0.35")
    elif any(k.startswith("wsp.wm.") for k in sd):
        errors.append("missing or invalid wsp.wm.O")
    if "wsp.alpha_keys" in sd:
        wm["alpha_keys_shape"] = list(sd["wsp.alpha_keys"].shape)
    summary = {}
    for family, limit in (("core", 2.0), ("coda", 25.0)):
        ds = [
            r["relative_drift"]
            for k, r in details.items()
            if k.startswith(family + "_lora.") and "relative_drift" in r
        ]
        if max(ds, default=0.0) > limit:
            warnings.append(f"{family} delta exceeds {limit}x baseline")
        summary[family + "_max_delta_vs_base"] = max(ds, default=0.0)
        summary[family + "_mean_delta_vs_base"] = sum(ds) / max(1, len(ds))
    return dict(
        file=Path(path).name,
        bytes=Path(path).stat().st_size,
        tensors=len(sd),
        format=meta.get("format", ""),
        verdict="FAIL" if errors else "WARN" if warnings else "PASS",
        warnings=["CRITICAL: " + w for w in errors] + warnings,
        num_modules=len(fp),
        modules=details,
        added=added,
        removed=removed,
        compared=sum("relative_drift" in r for r in details.values()),
        max_port_crosstalk=max(ins + outs, default=None),
        input_max_cos=max(ins, default=None),
        output_max_cos=max(outs, default=None),
        port_ortho_err=ortho,
        whitematter=wm,
        **summary,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument(
        "--base", help="Optional baseline adapter to compare"
    )
    p.add_argument(
        "--wsp",
        help="External port file. Embedded matrices are also recognized.",
    )
    p.add_argument("--port",action="append",help="Port tensor name. Repeat for multiple matrices.")
    p.add_argument("--layout",type=Path,help="JSON tensor shape and dtype map")
    p.add_argument("--details", action="store_true")
    p.add_argument(
        "--strict", action="store_true", help="Return nonzero on warnings too"
    )
    args = p.parse_args()
    reports = []
    for file in args.files:
        try:
            report=inspect_adapter(file,args.base or "",args.wsp or "",ports=args.port or PORTS,
                         expected=json.loads(args.layout.read_bytes())if args.layout else None)
            if not args.details:
                report.pop("modules")
        except Exception as exc:
            report = dict(file=file, verdict="FAIL", warnings=[str(exc)])
        reports.append(report)
    print(json.dumps(reports, indent=2, allow_nan=False))
    if any(
        r["verdict"] == "FAIL" or args.strict and r["verdict"] != "PASS"
        for r in reports
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
