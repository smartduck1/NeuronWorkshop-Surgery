#!/usr/bin/env python3
"""
Steps 3 & 4 — Read-Only Live RTX 5000 A/B Evaluation of:
  Part A (Inkling-2-Mini):
    1. WhiteMatter A/B (`INK_WSP_WHITEMATTER=1` vs `0`) on `c9c_v3_blackwell_s025`
    2. Fundamental Split Loop-Controller Surgery (`c10_loop_ctrl_strong`):
         - v3 Loop Memory Controllers (`controllers.mlp.{gain,forget}` — active ONLY on Pass 1 & Pass 2!) at 0.65x
         - v3 Attention Projections (`wq_du, gate_attn, wo_ud`) at 0.25x (preserving Pass-0 coding syntax!)
    3. `c10_loop_ctrl_strong` + `INK_WSP_WHITEMATTER=1`
  Part B (Qwen4-35B-A3B Looped):
    1. WhiteMatter A/B (`Q4_WSP_WHITEMATTER=1` vs prior `9/10` baseline `q4_c2_best_loop_plus_wsp` WM=0)
    2. Fundamental Qwen4 Asymmetric Loop + Coda `cd_omega` Surgery (`q4_c3_asym_omega.safetensors`):
         - Early core L12..15 gates calmed (-0.20 -> sig~0.45) to anchor pass-1 features
         - Deep core L16..27 gates opened (+0.25..+0.60 -> sig~0.56..0.65) for stronger residual error correction
         - Top-32 spectral amplification on core_lora.pass_1/pass_2 (1.35x) & coda_lora.universal (1.25x)
         - Post-</think> `meta.cd_omega` ramped 0.72 -> 0.85 across L28..39 (vs flat 0.6484 stock)
NEVER overwrites active production bundles!
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _agreement()

import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import time
from typing import Any, Dict

import torch
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

import local_strata_surgery_lab as lab
import wsp_qwen4_surgery_lab as q4lab
from pack_strata_implants import EXPECTED_SHAPES, load_pairs, map_hf_to_strata
from wsp_live_port import WspLivePortClient
from wsp_surgery_toolkit import OrthogonalPortCalibrator, SurgeryDiffVerifier


def build_inkling_split_loop_ctrl(
    c8_path: str,
    v3_path: str,
    out_path: str,
    ctrl_scale: float = 0.65,
    attn_scale: float = 0.25,
) -> Dict[str, Any]:
    c8 = load_file(c8_path)
    v3_pairs = load_pairs(v3_path)
    out_sd = {k: v.clone() for k, v in c8.items()}

    for hf_mod, (A_v3, B_v3) in sorted(v3_pairs.items()):
        tname = map_hf_to_strata(hf_mod)
        sc = ctrl_scale if ".controllers.mlp." in tname else attn_scale
        suffix = ".".join(tname.split(".")[4:])
        exp_N, exp_K = EXPECTED_SHAPES[suffix]
        Af = A_v3.float().contiguous()
        Bf = (B_v3.float() * float(sc)).contiguous()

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
    save_file(out_sd, out_path, metadata={"format": "strata_wsp_c10_split_loop_ctrl", "ctrl_scale": str(ctrl_scale), "attn_scale": str(attn_scale)})
    diff = SurgeryDiffVerifier.verify_diff(c8_path, out_path)
    assert diff["certificate"] == "PASS_SAFE", f"Safety check failed: {diff}"
    return diff


def eval_inkling_with_wm(name: str, bundle_path: str, wm_on: bool) -> Dict[str, Any]:
    prev_wm = os.environ.get("INK_WSP_WHITEMATTER")
    os.environ["INK_WSP_WHITEMATTER"] = "1" if wm_on else "0"
    try:
        r = lab.evaluate_candidate(name, bundle_path, code_scale=0.015)
        r["whitematter"] = wm_on
        print(
            f"  -> {name:28s} (WM={wm_on}) | safe={r['anchor_safe']} | code={r['code_score']}/4 | "
            f"reas={r['reasoning_score']}/4 | TOTAL={r['total_score']}/8 | pass12_cos={r['code_coherence'].get('pass12_cos')} | "
            f"code={ {k: v['ok'] for k, v in r['code_details'].items()} } | reas={ {k: v['ok'] for k, v in r['reas_details'].items()} }"
        )
        return r
    finally:
        if prev_wm is None:
            os.environ.pop("INK_WSP_WHITEMATTER", None)
        else:
            os.environ["INK_WSP_WHITEMATTER"] = prev_wm


def build_q4_c3_asym_omega(stock_loop: str, out_path: str) -> Dict[str, Any]:
    from safetensors import safe_open
    with safe_open(stock_loop, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        sd = {k: f.get_tensor(k) for k in f.keys()}

    out = {}
    tuned_gates, tuned_loras = 0, 0
    for k, v in sd.items():
        m_g = re.match(r"mixers\.(\d+)\.gate\.weight$", k)
        if m_g:
            il = int(m_g.group(1))
            if il <= 15:
                # Calm early core mixer gates (L12..15: -0.20 -> sig~0.45) to preserve anchor grounding
                bias = -0.20
            else:
                # Open deep core mixer gates (L16..27: +0.25 -> +0.60) for stronger residual error correction
                frac = (il - 16) / 11.0
                bias = 0.25 + 0.35 * frac
            out[k] = (v.float() + bias).to(torch.bfloat16).contiguous()
            tuned_gates += 1
            continue
        if k == "meta.cd_omega":
            # Ramp post-</think> coda omega from 0.72 (L28) -> 0.85 (L39) vs flat 0.6484 stock!
            n = v.numel()
            ramp = torch.linspace(0.72, 0.85, steps=n, dtype=torch.float32).reshape(v.shape)
            out[k] = ramp.to(v.dtype).contiguous()
            continue
        out[k] = v

    for k in list(out.keys()):
        if (k.startswith("core_lora.pass_1.") or k.startswith("core_lora.pass_2.") or k.startswith("coda_lora.universal.")) and k.endswith("_b.weight"):
            B = out[k].float()
            gain = 1.35 if k.startswith("core_lora.") else 1.25
            U, S, Vh = torch.linalg.svd(B, full_matrices=False)
            k_top = min(32, S.numel())
            S_new = S.clone()
            S_new[:k_top] = S_new[:k_top] * gain
            B_new = (U * S_new.unsqueeze(0)) @ Vh
            out[k] = B_new.to(torch.bfloat16).contiguous()
            tuned_loras += 1

    save_file(out, out_path, metadata=meta)
    return {"path": out_path, "tuned_gates": tuned_gates, "tuned_loras": tuned_loras}


def main():
    c8_path = os.path.join(lab.LEDGER_DIR, "c8_deconflicted_zero_crosstalk.safetensors")
    v3_dir = os.path.join(lab.LEDGER_DIR, "v3_blackwell")
    v3_path = os.path.join(v3_dir, "inkling2_joint_v3_lora.safetensors")
    c9c_path = os.path.join(lab.LEDGER_DIR, "c9c_v3_blackwell_s025.safetensors")
    c10_path = os.path.join(lab.LEDGER_DIR, "c10_v3_split_loop_ctrl.safetensors")

    print("=== PART A: INKLING-2-MINI WHITEMATTER A/B + FUNDAMENTAL SPLIT LOOP-CONTROLLER SURGERY ===")
    diff_c10 = build_inkling_split_loop_ctrl(c8_path, v3_path, c10_path, ctrl_scale=0.65, attn_scale=0.25)
    print(f"[BUILT] c10_v3_split_loop_ctrl (ctrl=0.65x, attn=0.25x) | cert={diff_c10['certificate']} | port_ortho={diff_c10['port_ortho_err']:.1e} | port_ct={diff_c10['port_crosstalk_after']}")

    ink_results = {}
    ink_results["ink_c9c_wm_on"] = eval_inkling_with_wm("ink_c9c_wm_on", c9c_path, wm_on=True)
    ink_results["ink_c10_split_ctrl_wm_off"] = eval_inkling_with_wm("ink_c10_split_ctrl_wm_off", c10_path, wm_on=False)
    ink_results["ink_c10_split_ctrl_wm_on"] = eval_inkling_with_wm("ink_c10_split_ctrl_wm_on", c10_path, wm_on=True)

    print("\n=== PART B: QWEN4-35B-A3B LOOPED WHITEMATTER A/B + ASYMMETRIC LOOP & CD_OMEGA SURGERY ===")
    q4_c1 = os.path.join(q4lab.LEDGER_DIR, "q4_c1_surg_gate_lora.safetensors")
    q4_c3 = os.path.join(q4lab.LEDGER_DIR, "q4_c3_asym_omega.safetensors")
    c3_info = build_q4_c3_asym_omega(q4lab.STOCK_LOOP, q4_c3)
    print(f"[BUILT] q4_c3_asym_omega: {c3_info}")

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    port_cli = WspLivePortClient(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_live_port.bin'))
    srv = launcher.start_relay()
    q4_results = {}
    try:
        launcher.state["whitematter"] = True
        os.environ["Q4_WSP_WHITEMATTER"] = "1"
        q4_results["q4_c1_wsp_wm_on"] = q4lab.run_eval_arm(
            launcher, "q4_c1_wsp_wm_on", loop_passes=2, loop_file=q4_c1, wsp_on=True, port_cli=port_cli
        )
        q4_results["q4_c3_asym_omega_wsp_wm_on"] = q4lab.run_eval_arm(
            launcher, "q4_c3_asym_omega_wsp_wm_on", loop_passes=2, loop_file=q4_c3, wsp_on=True, port_cli=port_cli
        )
    finally:
        os.environ.pop("Q4_WSP_WHITEMATTER", None)
        srv.shutdown()
        launcher.stop_inkling()

    out_rep = os.path.join(v3_dir, "whitematter_and_loop_surgery_report.json")
    with open(out_rep, "w", encoding="utf-8") as f:
        json.dump({"inkling": ink_results, "qwen4": q4_results}, f, indent=2)
    print(f"\nSaved complete Step 3 & 4 report to: {out_rep} (all active bundles untouched!)")


if __name__ == "__main__":
    main()
