#!/usr/bin/env python3
"""
Read-only surgical layer-selective graft sweep for Blackwell v3 LoRA on RTX 5000:
Tests keeping L23 readout calm (0.00x / 0.10x) while applying Blackwell v3 cleanly
to the 3x Looped Core (L11 & L17) -> aiming for BOTH c8's coding (3-4/4) AND v3's
boosted reasoning (2+/4)! NEVER overwrites the active bundle!
"""
import json
import os
import re
import sys
from typing import Dict

import torch
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools')
sys.path.insert(0, WSP_DIR)

import local_strata_surgery_lab as lab
from pack_strata_implants import EXPECTED_SHAPES, load_pairs, map_hf_to_strata
from wsp_signal_tracer import _subspace_alignment
from wsp_surgery_toolkit import OrthogonalPortCalibrator, SurgeryDiffVerifier


def build_layer_scaled_v3(c8_path: str, v3_path: str, out_path: str, layer_scales: Dict[int, float]) -> Dict:
    c8 = load_file(c8_path)
    v3_pairs = load_pairs(v3_path)
    out_sd = {k: v.clone() for k, v in c8.items()}

    for hf_mod, (A_v3, B_v3) in sorted(v3_pairs.items()):
        tname = map_hf_to_strata(hf_mod)
        L = int(re.search(r"layers\.(\d+)\.", tname).group(1))
        sc = float(layer_scales.get(L, 0.0))
        if sc <= 0.0:
            continue
        suffix = ".".join(tname.split(".")[4:])
        exp_N, exp_K = EXPECTED_SHAPES[suffix]
        Af = A_v3.float().contiguous()
        Bf = (B_v3.float() * sc).contiguous()

        if (tname + ".lora_A") in out_sd:
            A_c8 = out_sd[tname + ".lora_A"].float().contiguous()
            B_c8 = out_sd[tname + ".lora_B"].float().contiguous()
            Q_c8, _ = torch.linalg.qr(A_c8.T, mode="reduced")
            A_orth = Af - (Af @ Q_c8) @ Q_c8.T
            orig_rn = Af.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            new_rn = A_orth.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            A_orth = A_orth * (orig_rn / new_rn).clamp(max=1.10)
            A_cat = torch.cat([A_c8, A_orth], dim=0).to(torch.float32).contiguous()
            B_cat = torch.cat([B_c8, Bf], dim=1).to(torch.float32).contiguous()
            if A_cat.shape[0] > min(exp_N, exp_K):
                dW = B_cat @ A_cat
                U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                k_keep = max(1, min(min(exp_N, exp_K), int((S > 1e-6).sum().item())))
                sq = torch.sqrt(S[:k_keep])
                B_cat = (U[:, :k_keep] * sq.unsqueeze(0)).to(torch.float32).contiguous()
                A_cat = (sq.unsqueeze(1) * Vh[:k_keep, :]).to(torch.float32).contiguous()
            out_sd[tname + ".lora_A"] = A_cat
            out_sd[tname + ".lora_B"] = B_cat
        else:
            out_sd[tname + ".lora_A"] = Af.to(torch.float32).contiguous()
            out_sd[tname + ".lora_B"] = Bf.to(torch.float32).contiguous()

    OrthogonalPortCalibrator.recalibrate_ports_zero_crosstalk(out_sd)
    save_file(out_sd, out_path, metadata={"format": "strata_wsp_v3_layer_graft", "layer_scales": json.dumps(layer_scales)})
    diff = SurgeryDiffVerifier.verify_diff(c8_path, out_path)
    assert diff["certificate"] == "PASS_SAFE", f"Safety check failed: {diff}"
    return diff


def main():
    c8_path = os.path.join(lab.LEDGER_DIR, "c8_deconflicted_zero_crosstalk.safetensors")
    v3_dir = os.path.join(lab.LEDGER_DIR, "v3_blackwell")
    v3_path = os.path.join(v3_dir, "inkling2_joint_v3_lora.safetensors")

    arms = [
        ("c9c_v3_blackwell_s025", os.path.join(lab.LEDGER_DIR, "c9c_v3_blackwell_s025.safetensors"), None),
        ("c9d_v3_core_only_s050", os.path.join(lab.LEDGER_DIR, "c9d_v3_core_only_s050.safetensors"), {11: 0.50, 17: 0.50, 23: 0.00}),
        ("c9e_v3_core040_l23_010", os.path.join(lab.LEDGER_DIR, "c9e_v3_core040_l23_010.safetensors"), {11: 0.40, 17: 0.40, 23: 0.10}),
    ]
    results = {}
    for name, path, lscales in arms:
        if lscales is not None:
            diff = build_layer_scaled_v3(c8_path, v3_path, path, lscales)
            print(f"[BUILT] {name} ({lscales}) | cert={diff['certificate']} | port_ortho={diff['port_ortho_err']:.1e} | port_ct={diff['port_crosstalk_after']}")
        r = lab.evaluate_candidate(name, path, code_scale=0.015)
        results[name] = r
        print(
            f"   -> {name}: anchor={r['anchor_safe']} code={r['code_score']}/4 reas={r['reasoning_score']}/4 "
            f"TOTAL={r['total_score']}/8 | code={ {k: v['ok'] for k, v in r['code_details'].items()} } | "
            f"reas={ {k: v['ok'] for k, v in r['reas_details'].items()} }"
        )

    out_json = os.path.join(v3_dir, "v3_layer_graft_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved read-only layer-graft report to: {out_json} (active bundle untouched!)")


if __name__ == "__main__":
    main()
