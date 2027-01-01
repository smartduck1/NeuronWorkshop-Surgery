#!/usr/bin/env python3
"""
Round 2 Targeted Surgery Lab based on Round 1 empirical Arena discovery:
  - Round 1 showed:
      * c0_baseline:           code=4/4, reason=1/4 (5/8)
      * d1_code_attn_boost:    code=3/4, reason=1/4 (4/8)  [boosting wq/wr/gate_attn hurt 1 code test]
      * d2_loop_ctrl_reasoning:code=4/4, reason=1/4 (5/8)  [boosting L11/17 ctrl preserved 4/4 code!]
      * d4_balanced_code_reas: code=3/4, reason=2/4 (5/8)  [L23 calm 0.92 + ctrl boost + code_scale=0.020 DOUBLED reasoning!]
  - Hypothesis: Keep L11/17 attn projections untouched (1.0x -> 4/4 code) while applying L11/17
    loop-controller boost + L23 calm + Q_code coherence gain -> target 6/8 or 7/8!
"""
import gc
import json
import os
import shutil
import sys
import time
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools')
sys.path.insert(0, WSP_DIR)
import local_strata_surgery_lab as lab


def make_d6(base):
    """Keep L11/17 attn projections at 1.0x (4/4 code); boost L11/17 loop controllers 1.28x + L17 wo_ud 1.12x + L23 calm 0.90x."""
    out = {k: v.clone() for k, v in base.items()}
    for k in list(out.keys()):
        if not k.endswith(".lora_B"):
            continue
        if ".controllers.mlp." in k:
            out[k] = (out[k].float() * 1.28).contiguous()
        elif "layers.17.attn.wo_ud." in k:
            out[k] = (out[k].float() * 1.12).contiguous()
        elif "layers.23." in k:
            out[k] = (out[k].float() * 0.90).contiguous()
    return out


def make_d7(base):
    """Stronger multi-pass controller + anti-spiral: L11/17 ctrl 1.45x + L17 wo_ud 1.20x + L23 calm 0.85x."""
    out = {k: v.clone() for k, v in base.items()}
    for k in list(out.keys()):
        if not k.endswith(".lora_B"):
            continue
        if ".controllers.mlp." in k:
            out[k] = (out[k].float() * 1.45).contiguous()
        elif "layers.17.attn.wo_ud." in k:
            out[k] = (out[k].float() * 1.20).contiguous()
        elif "layers.23." in k:
            out[k] = (out[k].float() * 0.85).contiguous()
    return out


def main():
    c0_path = os.path.join(lab.LEDGER_DIR, "c0_baseline.safetensors")
    base_sd = load_file(c0_path)

    r2_cands = []
    for name, fn, csc in [
        ("c6_targeted_ctrl_l23calm", make_d6, 0.020),
        ("c7_strong_ctrl_l23calm", make_d7, 0.022),
    ]:
        sd = fn(base_sd)
        cp = os.path.join(lab.LEDGER_DIR, f"{name}.safetensors")
        save_file(sd, cp)
        r2_cands.append((name, cp, csc))

    # Release mmap handle before any commit copy on Windows!
    del base_sd
    gc.collect()

    r2_results = []
    for name, cp, csc in r2_cands:
        r = lab.evaluate_candidate(name, cp, code_scale=csc)
        print("   code_details:", r["code_details"])
        print("   reas_details:", {k: v["ok"] for k, v in r["reas_details"].items()})
        r2_results.append(r)

    # Also evaluate c0_baseline once to have full detailed breakdown in ledger
    base_res = lab.evaluate_candidate("c0_baseline", c0_path, code_scale=0.015)
    print("   c0 reas_details:", {k: v["ok"] for k, v in base_res["reas_details"].items()})

    all_safe = [r for r in ([base_res] + r2_results) if r["anchor_safe"]]
    all_safe.sort(key=lambda x: (x["total_score"], x["code_score"], x["reasoning_score"]), reverse=True)
    winner = all_safe[0]

    committed = False
    if winner["name"] != "c0_baseline" and winner["total_score"] > base_res["total_score"]:
        shutil.copy2(winner["bundle"], lab.DEFAULT_BUNDLE)
        committed = True
        print(f"\n[COMMITTED WINNER] {winner['name']} ({winner['total_score']}/{winner['max_score']} vs baseline {base_res['total_score']}/{base_res['max_score']}) -> {lab.DEFAULT_BUNDLE}")
    else:
        shutil.copy2(c0_path, lab.DEFAULT_BUNDLE)
        print(f"\n[KEPT BASELINE] Best={winner['name']} ({winner['total_score']}/{winner['max_score']}); kept c0_baseline cleanly.")

    ledger = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "head": winner["name"] if committed else "c0_baseline",
        "committed": committed,
        "baseline_checkpoint": c0_path,
        "round1_summary": {
            "c0_baseline": {"safe": True, "code": "4/4", "reason": "1/4", "total": "5/8", "pass12_cos": 0.9268},
            "d1_code_attn_boost": {"safe": True, "code": "3/4", "reason": "1/4", "total": "4/8", "pass12_cos": 0.8166},
            "d2_loop_ctrl_reasoning": {"safe": True, "code": "4/4", "reason": "1/4", "total": "5/8", "pass12_cos": 0.7864},
            "d3_svd_denoise": {"safe": True, "code": "3/4", "reason": "1/4", "total": "4/8", "pass12_cos": 0.8301},
            "d4_balanced_code_reas": {"safe": True, "code": "3/4", "reason": "2/4", "total": "5/8", "pass12_cos": 0.7798},
            "c5_hybrid_top2": {"safe": True, "code": "4/4", "reason": "1/4", "total": "5/8", "pass12_cos": 0.8177},
        },
        "round2_results": [base_res] + r2_results,
    }
    lp = os.path.join(lab.LEDGER_DIR, "ledger.json")
    with open(lp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"[LEDGER] Wrote {lp}")


if __name__ == "__main__":
    main()
