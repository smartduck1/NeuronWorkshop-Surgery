#!/usr/bin/env python3
"""Non-destructive read-only RTX 5000 A/B evaluation of:
  - c12a_c10_learned_wm: `c10` + real-gradient `L23->L6` semantic WhiteMatter (`wsp.wm.{Q,K,V,O}`)
  - c12b_c10_v4_s025_learned_wm: `c10` + 0.25x orthogonal `inkling2_joint_v4_dpo_lora` + learned WhiteMatter
Never overwrites `c10`, `c8`, or `inkling2_strata_wsp_bundle.safetensors`!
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

import json
import os
import sys
import time
import torch
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

import local_strata_surgery_lab as lab
from integrate_v3_blackwell import build_stacked_v3_bundle


def _inject_learned_wm(bundle_path: str, wm_path: str, out_path: str) -> dict:
    sd = {k: v.clone() for k, v in load_file(bundle_path).items()}
    wm = load_file(wm_path)
    # Protect [Q_port | Q_calc | Q_code] cleanly
    qs = [sd[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in sd]
    Q_orth, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")
    max_ct = 0.0
    gate = float(wm["wsp.wm.gate"].item()) if "wsp.wm.gate" in wm else 0.17
    for k in ("wsp.wm.Q", "wsp.wm.K", "wsp.wm.V", "wsp.wm.O"):
        assert k in wm, f"Missing {k} in {wm_path}"
        M = wm[k].float().contiguous()
        M = M - Q_orth @ (Q_orth.T @ M)
        if k != "wsp.wm.O":
            M = torch.nn.functional.normalize(M, dim=0)
        else:
            # Preserve trained O magnitude scaled by learned gate (never inflate to 1.0!)
            M = (M * max(0.25, min(1.0, abs(gate) * 2.5))).contiguous()
        ct = float((Q_orth.T @ torch.nn.functional.normalize(M, dim=0)).abs().max().item())
        max_ct = max(max_ct, ct)
        sd[k] = M.to(torch.float32).contiguous()
    save_file(sd, out_path, metadata={"format": "strata_wsp_learned_wm_v1"})
    return {"out_path": out_path, "wm_port_crosstalk": float(f"{max_ct:.2e}")}


def main():
    c10_path = os.path.join(lab.LEDGER_DIR, "c10_v3_split_loop_ctrl.safetensors")
    cloud_dir = os.path.join(WSP_DIR, "master_4in1_cloud_out")
    wm_path = os.path.join(cloud_dir, "inkling2_whitematter_v1.safetensors")
    v4_path = os.path.join(cloud_dir, "inkling2_joint_v4_dpo_lora.safetensors")

    c12a = os.path.join(lab.LEDGER_DIR, "c12a_c10_learned_wm.safetensors")
    c12b = os.path.join(lab.LEDGER_DIR, "c12b_c10_v4_s025_learned_wm.safetensors")
    c12c = os.path.join(lab.LEDGER_DIR, "c12c_c10_v4_s025_qport.safetensors")

    rep_a = _inject_learned_wm(c10_path, wm_path, c12a)
    print(f"[BUILD] c12a_c10_learned_wm -> {rep_a}", flush=True)

    st_c = build_stacked_v3_bundle(c10_path, v4_path, c12c, v3_scale=0.25)
    rep_b = _inject_learned_wm(c12c, wm_path, c12b)
    print(f"[BUILD] c12c_c10_v4_s025_qport -> cert={st_c['diff_certificate']} port_ct={st_c['port_crosstalk_after']}", flush=True)
    print(f"[BUILD] c12b_c10_v4_s025_learned_wm -> wm_ct={rep_b['wm_port_crosstalk']}", flush=True)

    # Read-only live A/B evaluation on RTX 5000 (with WhiteMatter ON!)
    os.environ["INK_WSP_WHITEMATTER"] = "1"
    results = {}
    for name, path in (
        ("c12a_c10_learned_wm", c12a),
        ("c12c_c10_v4_s025_qport", c12c),
        ("c12b_c10_v4_s025_learned_wm", c12b),
    ):
        print(f"\n=== LIVE RTX 5000 READ-ONLY EVAL: {name} ===", flush=True)
        t0 = time.time()
        ev = lab.evaluate_candidate(name, path)
        ev["eval_elapsed_s"] = round(time.time() - t0, 1)
        results[name] = ev
        print(
            f"[RESULT] {name}: total={ev.get('total_score')}/8 | code={ev.get('code_score')}/4 | "
            f"reas={ev.get('reasoning_score')}/4 | anchor={ev.get('anchor_safe')} | "
            f"pass12_cos={ev.get('telemetry', {}).get('code_coherence', {}).get('pass12_cos')}",
            flush=True,
        )

    out_json = os.path.join(lab.LEDGER_DIR, "eval_c12_learned_wm_v4_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved read-only A/B report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
