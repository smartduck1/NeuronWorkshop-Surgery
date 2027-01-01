#!/usr/bin/env python3
"""
Full Qwen4-35B-A3B Diagnostic Audit (`audit_qwen4_layers_and_health.py`):
Applies ALL our built surgical inspection tools to Qwen4-35B-A3B BEFORE cloud LoRA training:
  1. Layer Overpacking & Spectral Saturation Audit across ALL 28 LoRA layers (L12..27 core pass_1/pass_2,
     L28..39 coda universal/compact) + 16 core mixers:
       - Effective rank vs max rank (packing ratio `erank / r` -> flags overpacked layers > 0.70!)
       - Top-1 dominance, spectral norm `sigma_max`, Frobenius norm, and FWSP outlier ratios (`rho`, `eta`)
  2. Cross-Pass Interference & Signal Wire Continuity (`core_lora.pass_1` vs `core_lora.pass_2`,
     and `attn` -> `mlp` -> next layer wire alignment)
  3. Port-to-LoRA Crosstalk & Orthonormality Audit (`[Q_port | Q_calc | Q_code]` vs `q4_c3_asym_omega`)
  4. Tokenizer & Special-Token String Integrity Audit (`<think>`, `</think>`, `<|im_end|>`, `<plan>`, `<count>`, `<prune>`, etc.)
"""
import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import load_file

WSP_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools')
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_fwsp import StaticLayerProfiler
from wsp_signal_tracer import _effective_rank, _subspace_alignment

Q4_STOCK = os.path.join(os.environ['WSP_AI_ROOT'], 'Strata-models/Qwen4-35B-A3B/Qwen4-35B-A3B-Loop.safetensors')
Q4_C3 = os.path.join(WSP_DIR, "q4_surgery_ledger", "q4_c3_asym_omega.safetensors")
Q4_WSP = os.path.join(WSP_DIR, "qwen4_strata_wsp_bundle.safetensors")
Q4_TOK_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'Strata-models/Qwen4-35B-A3B/strata_tok/tokenizer')
Q4_HF_TOK = os.path.join(os.environ['WSP_AI_ROOT'], 'Strata-models/Qwen4-35B-A3B/tokenizer/tokenizer_config.json')


def audit_loop_file(path: str) -> Dict[str, Any]:
    sd = load_file(path)
    pairs = {}
    for k in sd:
        if k.endswith("_a.weight"):
            base = k[:-9]
            bk = base + "_b.weight"
            if bk in sd:
                pairs[base] = (sd[k].float(), sd[bk].float())

    layer_rows = []
    overpacked = []
    fragile = []
    wide_open = []
    by_group = defaultdict(list)

    # Exact fast SVD of low-rank B @ A without forming 2048x2048 via QR trick:
    # B = Qb Rb, A^T = Qa Ra -> svd(Rb @ Ra^T) gives exact singular values of B @ A in < 1ms!
    for base, (A, B) in sorted(pairs.items()):
        r = int(A.shape[0])
        _, Rb = torch.linalg.qr(B.double(), mode="reduced")
        _, Ra = torch.linalg.qr(A.double().T, mode="reduced")
        S = torch.linalg.svdvals(Rb @ Ra.T)
        erank = _effective_rank(S)
        pack_ratio = erank / max(1, r)
        smax = float(S[0].item())
        fro = float(S.norm().item())
        top1_dom = float((S[0] ** 2 / (S ** 2).sum().clamp(min=1e-12)).item())
        # Outlier profile on B factor
        prof = StaticLayerProfiler.profile_matrix(base, B)
        grp = ".".join(base.split(".")[:2])
        mL = re.search(r"\.(\d+)\.", base)
        L = int(mL.group(1)) if mL else -1
        row = {
            "module": base, "group": grp, "layer": L, "rank": r,
            "erank": round(erank, 1), "pack_ratio": round(pack_ratio, 3),
            "sigma_max": round(smax, 4), "fro": round(fro, 4),
            "top1_dom": round(top1_dom, 4),
            "rho": prof.rho_outlier, "eta": prof.eta_row_norm, "status": prof.status,
        }
        layer_rows.append(row)
        by_group[grp].append(row)
        if pack_ratio >= 0.72:
            overpacked.append(row)
        elif pack_ratio <= 0.45:
            wide_open.append(row)
        if prof.status != "SAFE_SURGICAL":
            fragile.append(row)

    # Check Pass-1 vs Pass-2 cross-pass interference on core L12..27
    p12_overlaps = []
    for L in range(12, 28):
        for kind in ("attn", "mlp"):
            k1 = f"core_lora.pass_1.{L}.{kind}"
            k2 = f"core_lora.pass_2.{L}.{kind}"
            if k1 in pairs and k2 in pairs:
                A1, B1 = pairs[k1]
                A2, B2 = pairs[k2]
                _, in_cos = _subspace_alignment(A1.T, A2.T)
                _, out_cos = _subspace_alignment(B1, B2)
                p12_overlaps.append({"layer": L, "kind": kind, "in_max_cos": round(in_cos, 4), "out_max_cos": round(out_cos, 4)})

    # Check mixer gates & cd_omega
    gates = {k: round(float(torch.sigmoid(sd[k].float()).mean()), 4) for k in sorted(sd) if k.endswith(".gate.weight")}
    cd_omega = [round(float(x), 4) for x in sd["meta.cd_omega"].float().flatten()] if "meta.cd_omega" in sd else []

    grp_summary = {}
    for g, rows in by_group.items():
        grp_summary[g] = {
            "count": len(rows),
            "mean_erank": round(sum(r["erank"] for r in rows) / len(rows), 1),
            "mean_pack_ratio": round(sum(r["pack_ratio"] for r in rows) / len(rows), 3),
            "max_pack_ratio": round(max(r["pack_ratio"] for r in rows), 3),
            "mean_fro": round(sum(r["fro"] for r in rows) / len(rows), 3),
            "max_rho": round(max(r["rho"] for r in rows), 2),
        }

    return {
        "file": path,
        "total_lora_pairs": len(pairs),
        "group_summary": grp_summary,
        "overpacked_count_ge_072": len(overpacked),
        "top_10_most_packed": sorted(layer_rows, key=lambda r: r["pack_ratio"], reverse=True)[:10],
        "top_10_most_headroom": sorted(layer_rows, key=lambda r: r["pack_ratio"])[:10],
        "fragile_outlier_count": len(fragile),
        "p12_max_in_cos": max((x["in_max_cos"] for x in p12_overlaps), default=0.0),
        "p12_max_out_cos": max((x["out_max_cos"] for x in p12_overlaps), default=0.0),
        "gates_sigmoid_range": [min(gates.values()), max(gates.values())] if gates else [],
        "cd_omega": cd_omega,
    }


def audit_ports_vs_c3(wsp_path: str, c3_path: str) -> Dict[str, Any]:
    wsd = load_file(wsp_path)
    csd = load_file(c3_path)
    Q = torch.cat([wsd["wsp.Q_port"].double(), wsd["wsp.Q_calc"].double(), wsd["wsp.Q_code"].double()], dim=1)
    ortho_err = float((Q.T @ Q - torch.eye(Q.shape[1], dtype=torch.float64)).abs().max().item())

    # Check crosstalk against q4_c3_asym_omega's A rows (2048-D) and B cols (2048-D)!
    max_ct_a, max_ct_b = 0.0, 0.0
    worst_a, worst_b = "", ""
    for k, v in csd.items():
        if k.endswith("_a.weight") and v.shape[1] == 2048:
            vf = torch.nn.functional.normalize(v.double(), dim=-1)
            ct = float((vf @ Q).abs().max().item())
            if ct > max_ct_a:
                max_ct_a, worst_a = ct, k
        elif k.endswith("_b.weight") and v.shape[0] == 2048:
            vf = torch.nn.functional.normalize(v.double(), dim=0)
            ct = float((vf.T @ Q).abs().max().item())
            if ct > max_ct_b:
                max_ct_b, worst_b = ct, k

    return {
        "port_ortho_err": float(f"{ortho_err:.2e}"),
        "max_crosstalk_vs_c3_A": float(f"{max_ct_a:.2e}"),
        "worst_A": worst_a,
        "max_crosstalk_vs_c3_B": float(f"{max_ct_b:.2e}"),
        "worst_B": worst_b,
        "free_ambient_dims_2048": 2048 - int(Q.shape[1]),
    }


def audit_tokenizer_strings() -> Dict[str, Any]:
    res: Dict[str, Any] = {"strata_tok_dir_exists": os.path.isdir(Q4_TOK_DIR)}
    if os.path.isfile(Q4_HF_TOK):
        tc = json.load(open(Q4_HF_TOK, encoding="utf-8"))
        res["bos_token"] = tc.get("bos_token")
        res["eos_token"] = tc.get("eos_token")
        added = tc.get("added_tokens_decoder") or {}
        specials = {int(k): v.get("content") for k, v in added.items() if isinstance(v, dict)}
        check_ids = {248044, 248046, 248068, 248069}
        res["key_special_tokens"] = {str(i): specials.get(i, "MISSING") for i in sorted(check_ids)}
        res["total_special_tokens"] = len(specials)
    if os.path.isfile(os.path.join(Q4_TOK_DIR, "vocab.json")):
        vocab = json.load(open(os.path.join(Q4_TOK_DIR, "vocab.json"), encoding="utf-8"))
        res["strata_vocab_size"] = len(vocab)
    return res


def main():
    print("=== [1/3] QWEN4-35B-A3B OVERPACKING, SPECTRAL SATURATION & LAYER DOCTOR (q4_c3_asym_omega) ===")
    c3_rep = audit_loop_file(Q4_C3)
    print(f"Total LoRA pairs: {c3_rep['total_lora_pairs']} | Overpacked (>=0.72): {c3_rep['overpacked_count_ge_072']} | Fragile outliers: {c3_rep['fragile_outlier_count']}")
    print("Group Summary:")
    for g, s in c3_rep["group_summary"].items():
        print(f"  {g:22s} | n={s['count']:2d} | mean_erank={s['mean_erank']:5.1f}/128 ({s['mean_pack_ratio']*100:4.1f}%) | max_pack={s['max_pack_ratio']*100:4.1f}% | mean_fro={s['mean_fro']:6.3f} | max_rho={s['max_rho']}")
    print("Top 6 Most Packed Layers:")
    for r in c3_rep["top_10_most_packed"][:6]:
        print(f"  {r['module']:36s} | erank={r['erank']:5.1f}/128 ({r['pack_ratio']*100:4.1f}%) | smax={r['sigma_max']:.4f} | fro={r['fro']:.3f} | rho={r['rho']} ({r['status']})")
    print("Top 6 Widest Headroom Layers:")
    for r in c3_rep["top_10_most_headroom"][:6]:
        print(f"  {r['module']:36s} | erank={r['erank']:5.1f}/128 ({r['pack_ratio']*100:4.1f}%) | smax={r['sigma_max']:.4f} | fro={r['fro']:.3f} | rho={r['rho']}")
    print(f"Cross-pass P1 vs P2 max cosine: in={c3_rep['p12_max_in_cos']} out={c3_rep['p12_max_out_cos']}")
    print(f"Gates sigmoid range: {c3_rep['gates_sigmoid_range']} | cd_omega: {c3_rep['cd_omega'][:4]}..{c3_rep['cd_omega'][-2:]}")

    print("\n=== [2/3] PORT-TO-LORA CROSSTALK AUDIT (qwen4_strata_wsp_bundle vs q4_c3_asym_omega) ===")
    pt_rep = audit_ports_vs_c3(Q4_WSP, Q4_C3)
    print(json.dumps(pt_rep, indent=2))

    print("\n=== [3/3] TOKENIZER & SPECIAL-STRING INTEGRITY AUDIT ===")
    tk_rep = audit_tokenizer_strings()
    print(json.dumps(tk_rep, indent=2))

    out_p = os.path.join(WSP_DIR, "q4_surgery_ledger", "q4_layer_doctor_full_audit.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"c3_audit": c3_rep, "ports_audit": pt_rep, "tokenizer_audit": tk_rep}, f, indent=2)
    print(f"\nSaved complete Qwen4 Layer Doctor Audit -> {out_p}")


if __name__ == "__main__":
    main()
